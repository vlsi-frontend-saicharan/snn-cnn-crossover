// conv_layer_zc.sv : event-driven (zero-skipping) CNN layer for layers 2..4.
//   conv3x3 (pad 1, BN folded) on an 8-bit activation map -> ReLU -> requantise ((y*M + 2^15) >> 16, clip 0..255) -> 2x2 max-pool,
//   16 output channels in parallel.  Same integers as conv_layer.sv (IS_SNN=0) / hwgolden.py: only the ORDER of the additions
//   changes, and taps whose input activation is 0 (or whose position is padding) are never visited.
// Per neuron (pooled pixel, group of 16 output channels, 2x2 sub-position):
//   producer : walks the 9 positions x GIN input-channel groups, reads the 128-bit activation word (16 channels x 8 bit),
//              skips padding and all-zero words, and puts a non-zero word into a one-word buffer (nword/nmask) while the
//              consumer is busy.  nmask[i] = (activation byte i != 0).
//   consumer : takes the lowest set bit of the mask each clock, reads the weight word of that tap (address
//              wbase + ci*9 + pos, the same address the dense engine uses), multiplies the 16 lane weights by the 8-bit
//              activation and adds to the 16 lane accumulators.
// So the cycle count is about (number of non-zero activations seen by the neuron) + (words) + fixed overhead, instead of CIN*9.
`timescale 1ns/1ps
module conv_layer_zc #(
    parameter int LID  = 2,
    parameter int CIN  = 16,
    parameter int COUT = 32,
    parameter int HIN  = 24
)(
    input  logic         clk,
    input  logic         rst,
    input  logic         start,
    input  logic         first_step,        // unused (kept so the port list equals conv_layer_zs)
    input  logic         clr_cnt,           // clears the tap counter (start of a sample)
    input  logic         ld_we,
    input  logic [3:0]   ld_sel,
    input  logic [19:0]  ld_addr,
    input  logic [127:0] ld_data,
    output logic [12:0]  src_addr,          // word address into the activation memory of the previous layer (registered)
    input  logic [127:0] src_data,          // activation word, valid 2 clocks after the address counters are set
    input  logic [12:0]  o_ra,
    output logic [127:0] o_rd,
    output logic         done,
    output logic [31:0]  taps               // number of non-zero activation taps executed since clr_cnt
);
    localparam int G    = COUT / 16;
    localparam int GIN  = CIN / 16;
    localparam int HO   = HIN / 2;
    localparam int NK   = CIN * 9;
    localparam int WD   = G * NK;
    localparam int ADEP = HO * HO * G;
    localparam int GA   = (G < 2) ? 2 : G;   // parameter arrays never single-element

    typedef enum logic [3:0] {S_IDLE, S_RUN, S_FL, S_E1, S_E2, S_E3, S_E4, S_ADV} st_t;
    st_t st;
    typedef enum logic [2:0] {P_OFF, P_ADDR, P_W1, P_W2, P_HOLD, P_NEXT, P_END} pt_t;
    pt_t pst;

    logic [4:0]  py, px;
    logic [3:0]  g;
    logic [1:0]  sub;
    logic [1:0]  ky, kx;
    logic [3:0]  gi;
    logic [15:0] wbase;
    logic [1:0]  fcnt;

    // ---------------------------------------------------------------- address generation
    logic signed [7:0] yv, xv, yy, xx;
    logic        pad;
    logic [7:0]  yu, xu;
    logic [16:0] saddr_c, awa;
    logic [3:0]  pos9;
    always_comb begin
        yv  = $signed({2'b00, py, 1'b0}) + $signed({7'b0, sub[1]});
        xv  = $signed({2'b00, px, 1'b0}) + $signed({7'b0, sub[0]});
        yy  = yv + $signed({6'b0, ky}) - 8'sd1;
        xx  = xv + $signed({6'b0, kx}) - 8'sd1;
        pad = (yy < 0) || (yy >= HIN) || (xx < 0) || (xx >= HIN);
        yu  = pad ? 8'd0 : yy[7:0];
        xu  = pad ? 8'd0 : xx[7:0];
        saddr_c = (17'(yu) * 17'(HIN) + 17'(xu)) * 17'(GIN) + 17'(gi);
        pos9    = 4'(ky) * 4'd3 + 4'(kx);
        awa     = (17'(py) * 17'(HO) + 17'(px)) * 17'(G) + 17'(g);
    end

    // ---------------------------------------------------------------- per-channel parameters (bias, requantisation multiplier)
    logic signed [31:0] bias_v [0:15];
    logic        [31:0] tm_v   [0:15];
    genvar j;
    generate
        for (j = 0; j < 16; j++) begin : g_par
            logic signed [31:0] bm [0:GA-1];
            logic        [31:0] tm [0:GA-1];
            always_ff @(posedge clk) begin
                if (ld_we && ld_sel == 4'(4 + LID) && ld_addr[3:0] == 4'(j)) bm[ld_addr[19:4]] <= ld_data[31:0];
                if (ld_we && ld_sel == 4'(8 + LID) && ld_addr[3:0] == 4'(j)) tm[ld_addr[19:4]] <= ld_data[31:0];
            end
            assign bias_v[j] = bm[g];
            assign tm_v[j]   = tm[g];
        end
    endgenerate

    // ---------------------------------------------------------------- memories
    logic [127:0] wd_o;
    logic [16:0]  wa_r;
    ram_sdp #(.W(128), .D(WD)) u_w (
        .clk(clk), .we(ld_we && ld_sel == 4'(LID)), .wa(ld_addr[16:0]), .wd(ld_data), .ra(wa_r), .rd(wd_o));

    logic [127:0] aw_d, ard;
    logic         a_we;
    ram_sdp #(.W(128), .D(ADEP)) u_a (
        .clk(clk), .we(a_we), .wa(awa), .wd(aw_d), .ra({4'b0, o_ra}), .rd(ard));
    assign o_rd = ard;

    // ---------------------------------------------------------------- activation scan (producer) and tap issue (consumer)
    logic [15:0]  nz;                       // non-zero byte flags of the word on src_data
    always_comb for (int i = 0; i < 16; i++) nz[i] = (src_data[8*i +: 8] != 8'd0);

    logic [15:0]  nmask, mask;
    logic [127:0] nword, mword;
    logic [3:0]   npos, ngi, mpos, mgi;
    logic         nvalid;

    logic [3:0]   bsel;
    logic         tap_go;
    logic [7:0]   ci_t, act;
    logic [16:0]  wtap;
    always_comb begin
        bsel = 4'd0;
        for (int i = 15; i >= 0; i--) if (mask[i]) bsel = 4'(i);
        tap_go = (mask != 16'd0);
        ci_t   = {mgi, bsel};
        act    = mword[8*bsel +: 8];
        wtap   = 17'(wbase) + 17'(ci_t) * 17'd9 + 17'(mpos);
    end

    // ---------------------------------------------------------------- MAC pipeline (tap issue at clock k -> acc updated at k+5)
    logic        v1, v2, v3, v4;
    logic [7:0]  a1, a2, a3;
    logic [127:0] w3;
    logic signed [15:0] p4  [0:15];
    logic signed [31:0] acc [0:15];

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0;
        end else begin
            v1 <= tap_go;  v2 <= v1;  v3 <= v2;  v4 <= v3;
        end
        src_addr <= saddr_c[12:0];
        wa_r     <= wtap;
        w3       <= wd_o;
        a1 <= act; a2 <= a1; a3 <= a2;
        if (clr_cnt)      taps <= 32'd0;
        else if (tap_go)  taps <= taps + 32'd1;
        for (int k = 0; k < 16; k++) begin
            p4[k] <= $signed({1'b0, a3}) * $signed(w3[8*k +: 8]);
            if (st == S_IDLE || st == S_E1) acc[k] <= 32'sd0;
            else if (v4)                    acc[k] <= acc[k] + p4[k];
        end
    end

    // ---------------------------------------------------------------- epilogue (identical to conv_layer.sv, CNN part)
    logic signed [31:0] accb [0:15];
    logic        [31:0] yr   [0:15];
    logic        [63:0] prod [0:15];
    logic        [7:0]  pm   [0:15];
    logic        [63:0] osh_c [0:15];
    logic        [7:0]  o_c   [0:15];
    always_comb begin
        for (int k = 0; k < 16; k++) begin
            osh_c[k] = (prod[k] + 64'd32768) >> 16;
            o_c[k]   = (osh_c[k] > 64'd255) ? 8'd255 : osh_c[k][7:0];
        end
    end
    always_comb begin
        aw_d = '0;
        for (int k = 0; k < 16; k++) aw_d[8*k +: 8] = pm[k];
    end
    assign a_we = (st == S_E4) && (sub == 2'd3);

    // ---------------------------------------------------------------- control
    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            st <= S_IDLE; pst <= P_OFF; nvalid <= 1'b0; mask <= 16'd0;
        end else begin
            // consumer: one tap per clock, then take the buffered word
            if (mask != 16'd0) mask <= mask & (mask - 16'd1);
            else if (nvalid) begin
                mask <= nmask; mword <= nword; mpos <= npos; mgi <= ngi; nvalid <= 1'b0;
            end
            // producer
            case (pst)
            P_ADDR: pst <= pad ? P_NEXT : P_W1;
            P_W1:   pst <= P_W2;
            P_W2: begin
                if (nz != 16'd0) begin
                    nmask <= nz; nword <= src_data; npos <= pos9; ngi <= gi; nvalid <= 1'b1; pst <= P_HOLD;
                end else pst <= P_NEXT;
            end
            P_HOLD: if (!nvalid) pst <= P_NEXT;
            P_NEXT: begin
                if (gi != 4'(GIN - 1)) begin gi <= gi + 4'd1; pst <= P_ADDR; end
                else begin
                    gi <= 4'd0;
                    if (kx != 2'd2) begin kx <= kx + 2'd1; pst <= P_ADDR; end
                    else begin
                        kx <= 2'd0;
                        if (ky != 2'd2) begin ky <= ky + 2'd1; pst <= P_ADDR; end
                        else pst <= P_END;
                    end
                end
            end
            default: ;
            endcase

            case (st)
            S_IDLE: if (start) begin
                py <= '0; px <= '0; g <= '0; sub <= '0; ky <= '0; kx <= '0; gi <= '0; wbase <= '0;
                pst <= P_ADDR; st <= S_RUN;
            end
            S_RUN: if (pst == P_END && !nvalid && mask == 16'd0) begin
                fcnt <= 2'd0; st <= S_FL;
            end
            S_FL: begin
                if (fcnt == 2'd3) begin
                    for (int k = 0; k < 16; k++) accb[k] <= acc[k] + bias_v[k];
                    st <= S_E1;
                end else fcnt <= fcnt + 2'd1;
            end
            S_E1: begin
                for (int k = 0; k < 16; k++) yr[k] <= accb[k][31] ? 32'd0 : accb[k];
                st <= S_E2;
            end
            S_E2: begin
                for (int k = 0; k < 16; k++) prod[k] <= yr[k] * tm_v[k];
                st <= S_E3;
            end
            S_E3: begin
                for (int k = 0; k < 16; k++)
                    if (sub == 2'd0) pm[k] <= o_c[k];
                    else             pm[k] <= (o_c[k] > pm[k]) ? o_c[k] : pm[k];
                st <= S_E4;
            end
            S_E4: st <= S_ADV;
            S_ADV: begin
                ky <= 2'd0; kx <= 2'd0; gi <= 4'd0;
                if (sub != 2'd3) begin
                    sub <= sub + 2'd1; pst <= P_ADDR; st <= S_RUN;
                end else begin
                    sub <= 2'd0;
                    if (g != 4'(G - 1)) begin
                        g <= g + 4'd1; wbase <= wbase + 16'(NK); pst <= P_ADDR; st <= S_RUN;
                    end else begin
                        g <= 4'd0; wbase <= 16'd0;
                        if (px != 5'(HO - 1)) begin
                            px <= px + 5'd1; pst <= P_ADDR; st <= S_RUN;
                        end else begin
                            px <= 5'd0;
                            if (py != 5'(HO - 1)) begin
                                py <= py + 5'd1; pst <= P_ADDR; st <= S_RUN;
                            end else begin
                                st <= S_IDLE; pst <= P_OFF; done <= 1'b1;
                            end
                        end
                    end
                end
            end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule
