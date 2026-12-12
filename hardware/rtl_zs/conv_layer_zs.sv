// conv_layer_zs.sv : event-driven (zero-skipping) SNN layer for layers 2..4.
//   conv3x3 (pad 1, BN folded) on a 1-bit spike map -> LIF -> 2x2 OR-pool, 16 output channels in parallel.
// Same integers as conv_layer.sv / hwgolden.py: only the ORDER of the additions changes (a sum does not depend on order),
// and taps whose input spike is 0 (or whose position is padding) are never visited.
// Per neuron (pooled pixel, group of 16 output channels, 2x2 sub-position):
//   producer : walks the 9 positions x GIN input-channel groups, reads the 16-bit spike word of each, skips padding and
//              all-zero words, and puts a non-zero word into a one-word buffer (nmask) while the consumer is busy.
//   consumer : takes the lowest set bit of the word each clock, reads the weight word of that tap (address
//              wbase + ci*9 + pos, the same address the dense engine uses) and adds it to the 16 lane accumulators.
// So the cycle count is about (number of spikes seen by the neuron) + (words) + fixed overhead, instead of CIN*9 taps.
`timescale 1ns/1ps
module conv_layer_zs #(
    parameter int LID  = 2,
    parameter int CIN  = 16,
    parameter int COUT = 32,
    parameter int HIN  = 24,
    parameter string VSTYLE = "auto"
)(
    input  logic         clk,
    input  logic         rst,
    input  logic         start,
    input  logic         first_step,        // t == 0 (membrane treated as 0)
    input  logic         clr_cnt,           // clears the tap counter (start of a sample)
    input  logic         ld_we,
    input  logic [3:0]   ld_sel,
    input  logic [19:0]  ld_addr,
    input  logic [127:0] ld_data,
    output logic [12:0]  src_addr,          // word address into the spike memory of the previous layer (registered)
    input  logic [127:0] src_data,          // spike word, valid 2 clocks after the address counters are set
    input  logic [12:0]  o_ra,
    output logic [127:0] o_rd,
    output logic         done,
    output logic [31:0]  taps               // number of spike taps executed since clr_cnt
);
    localparam int G    = COUT / 16;
    localparam int GIN  = CIN / 16;
    localparam int HO   = HIN / 2;
    localparam int NK   = CIN * 9;
    localparam int WD   = G * NK;
    localparam int ADEP = HO * HO * G;
    localparam int GA   = (G < 2) ? 2 : G;   // parameter arrays never single-element
    localparam int VDEP = HIN * HIN * G;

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
    logic [16:0] saddr_c, maddr, awa;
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
        maddr   = (17'(yv) * 17'(HIN) + 17'(xv)) * 17'(G) + 17'(g);
        awa     = (17'(py) * 17'(HO) + 17'(px)) * 17'(G) + 17'(g);
    end

    // ---------------------------------------------------------------- per-channel parameters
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

    logic [15:0] aw_d, ard;
    logic        a_we;
    ram_sdp #(.W(16), .D(ADEP)) u_a (
        .clk(clk), .we(a_we), .wa(awa), .wd(aw_d), .ra({4'b0, o_ra}), .rd(ard));
    assign o_rd = {112'b0, ard};

    logic [319:0] vm_rd, vm_wd;
    logic         vm_we;
    ram_sdp #(.W(320), .D(VDEP), .STYLE(VSTYLE)) u_v (
        .clk(clk), .we(vm_we), .wa(maddr), .wd(vm_wd), .ra(maddr), .rd(vm_rd));

    // ---------------------------------------------------------------- spike scan (producer) and tap issue (consumer)
    logic [15:0] nmask, mask;
    logic [3:0]  npos, ngi, mpos, mgi;
    logic        nvalid;

    logic [3:0]  bsel;
    logic        tap_go;
    logic [7:0]  ci_t;
    logic [16:0] wtap;
    always_comb begin
        bsel = 4'd0;
        for (int i = 15; i >= 0; i--) if (mask[i]) bsel = 4'(i);
        tap_go = (mask != 16'd0);
        ci_t   = {mgi, bsel};
        wtap   = 17'(wbase) + 17'(ci_t) * 17'd9 + 17'(mpos);
    end

    // ---------------------------------------------------------------- accumulate pipeline (tap issue at clock k -> acc updated at k+5)
    logic        v1, v2, v3, v4;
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
        if (clr_cnt)      taps <= 32'd0;
        else if (tap_go)  taps <= taps + 32'd1;
        for (int k = 0; k < 16; k++) begin
            p4[k] <= $signed({{8{w3[8*k+7]}}, w3[8*k +: 8]});
            if (st == S_IDLE || st == S_E1) acc[k] <= 32'sd0;
            else if (v4)                    acc[k] <= acc[k] + p4[k];
        end
    end

    // ---------------------------------------------------------------- epilogue (identical to conv_layer.sv, SNN part)
    function automatic logic signed [19:0] sat20(input logic signed [33:0] x);
        if (x > 34'sd524287)       return 20'sh7FFFF;
        else if (x < -34'sd524288) return 20'sh80000;
        else                       return x[19:0];
    endfunction

    logic signed [31:0] accb [0:15];
    logic signed [19:0] u_r  [0:15];
    logic signed [19:0] vn_r [0:15];
    logic        [15:0] pool_s;

    logic signed [19:0] vold_c [0:15];
    logic signed [33:0] usum_c [0:15];
    logic signed [19:0] u_c    [0:15];
    logic               s_c    [0:15];
    logic signed [33:0] vns_c  [0:15];
    always_comb begin
        for (int k = 0; k < 16; k++) begin
            vold_c[k] = first_step ? 20'sd0 : $signed(vm_rd[20*k +: 20]);
            usum_c[k] = (vold_c[k] >>> 1) + accb[k];
            u_c[k]    = sat20(usum_c[k]);
            s_c[k]    = (u_r[k] >= $signed(tm_v[k]));
            vns_c[k]  = $signed(u_r[k]) - (s_c[k] ? $signed(tm_v[k]) : 32'sd0);
        end
    end
    always_comb begin
        vm_wd = '0;
        for (int k = 0; k < 16; k++) vm_wd[20*k +: 20] = vn_r[k];
    end
    assign aw_d  = pool_s;
    assign vm_we = (st == S_E3);
    assign a_we  = (st == S_E4) && (sub == 2'd3);

    // ---------------------------------------------------------------- control
    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            st <= S_IDLE; pst <= P_OFF; nvalid <= 1'b0; mask <= 16'd0;
        end else begin
            // consumer: one tap per clock, then take the buffered word
            if (mask != 16'd0) mask <= mask & (mask - 16'd1);
            else if (nvalid) begin
                mask <= nmask; mpos <= npos; mgi <= ngi; nvalid <= 1'b0;
            end
            // producer
            case (pst)
            P_ADDR: pst <= pad ? P_NEXT : P_W1;
            P_W1:   pst <= P_W2;
            P_W2: begin
                if (src_data[15:0] != 16'd0) begin
                    nmask <= src_data[15:0]; npos <= pos9; ngi <= gi; nvalid <= 1'b1; pst <= P_HOLD;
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
                for (int k = 0; k < 16; k++) u_r[k] <= u_c[k];
                st <= S_E2;
            end
            S_E2: begin
                for (int k = 0; k < 16; k++) begin
                    vn_r[k] <= sat20(vns_c[k]);
                    if (sub == 2'd0) pool_s[k] <= s_c[k]; else pool_s[k] <= pool_s[k] | s_c[k];
                end
                st <= S_E3;
            end
            S_E3: st <= S_E4;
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
