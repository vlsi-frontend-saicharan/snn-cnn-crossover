// conv_layer.sv : one layer  conv3x3(pad 1, BN folded) -> activation -> 2x2 max-pool, 16 output lanes.
// CNN : acc = sum(a*w) + bias ; relu ; (y*M + 2^15)>>16 clipped to 0..255 ; pool = max
// SNN : acc = sum(spike gated w) + bias (layer 1: uint8 input, multiply) ; u = sat20((v>>1) + acc) ;
//       s = (u >= thr) ; v = sat20(u - thr*s) ; pool = OR     (membrane v kept in RAM per conv pixel)
// Same integers as hwgolden.py.  One tap per clock: neuron = (pooled pixel, group of 16 channels, 2x2 sub-position).
`timescale 1ns/1ps
module conv_layer #(
    parameter int LID    = 1,
    parameter int CIN    = 2,
    parameter int COUT   = 16,
    parameter int HIN    = 48,
    parameter bit IS_SNN = 1'b0,
    parameter bit FIRST  = 1'b0,
    parameter string VSTYLE = "auto"
)(
    input  logic         clk,
    input  logic         rst,
    input  logic         start,
    input  logic         first_step,        // SNN: t == 0 (membrane treated as 0)
    input  logic [5:0]   t_idx,             // layer 1 only: timestep (input offset)
    input  logic         ld_we,
    input  logic [3:0]   ld_sel,
    input  logic [19:0]  ld_addr,
    input  logic [127:0] ld_data,
    output logic [12:0]  src_addr,          // word address into the source memory (registered)
    input  logic [127:0] src_data,          // source word, valid 1 clock after src_addr
    input  logic [12:0]  o_ra,              // read port of this layer's output memory (next layer)
    output logic [127:0] o_rd,
    output logic         done
);
    localparam int G    = COUT / 16;
    localparam int GIN  = (CIN >= 16) ? CIN / 16 : 1;
    localparam int HO   = HIN / 2;
    localparam int NK   = CIN * 9;
    localparam int WD   = G * NK;
    localparam int OW   = IS_SNN ? 16 : 128;
    localparam int ADEP = HO * HO * G;
    localparam int GA   = (G < 2) ? 2 : G;   // parameter arrays never single-element
    localparam int VDEP = HIN * HIN * G;
    localparam bit MULT = (!IS_SNN) || FIRST;

    typedef enum logic [3:0] {S_IDLE, S_ISSUE, S_WAIT, S_E1, S_E2, S_E3, S_E4, S_ADV} st_t;
    st_t st;

    logic [4:0]  py, px;
    logic [3:0]  g;
    logic [1:0]  sub;
    logic [7:0]  ci;
    logic [1:0]  ky, kx;
    logic [15:0] kcnt, wbase;

    // ---------------------------------------------------------------- address generation (combinational from counters)
    logic signed [7:0] yv, xv, yy, xx;
    logic        pad;
    logic [7:0]  yu, xu, tci;
    logic [16:0] bidx, saddr_c, maddr, awa;
    logic [3:0]  lane_c;
    always_comb begin
        yv  = $signed({2'b00, py, 1'b0}) + $signed({7'b0, sub[1]});
        xv  = $signed({2'b00, px, 1'b0}) + $signed({7'b0, sub[0]});
        yy  = yv + $signed({6'b0, ky}) - 8'sd1;
        xx  = xv + $signed({6'b0, kx}) - 8'sd1;
        pad = (yy < 0) || (yy >= HIN) || (xx < 0) || (xx >= HIN);
        yu  = pad ? 8'd0 : yy[7:0];
        xu  = pad ? 8'd0 : xx[7:0];
        tci = 8'(t_idx * CIN) + ci;
        bidx    = 17'(tci) * 17'd2304 + 17'(yu) * 17'd48 + 17'(xu);
        if (FIRST) begin
            saddr_c = {4'b0000, bidx[16:4]};
            lane_c  = bidx[3:0];
        end else begin
            saddr_c = (17'(yu) * 17'(HIN) + 17'(xu)) * 17'(GIN) + 17'(ci[7:4]);
            lane_c  = ci[3:0];
        end
        maddr = (17'(yv) * 17'(HIN) + 17'(xv)) * 17'(G) + 17'(g);
        awa   = (17'(py) * 17'(HO) + 17'(px)) * 17'(G) + 17'(g);
    end

    // ---------------------------------------------------------------- per-channel parameters (bias, threshold / multiplier)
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

    logic [OW-1:0] aw_d, ard;
    logic [127:0]  awf;
    logic          a_we;
    ram_sdp #(.W(OW), .D(ADEP)) u_a (
        .clk(clk), .we(a_we), .wa(awa), .wd(aw_d), .ra({4'b0, o_ra}), .rd(ard));
    assign o_rd = {{(128-OW){1'b0}}, ard};

    logic [319:0] vm_rd, vm_wd;
    logic         vm_we;
    generate
        if (IS_SNN) begin : g_vm
            ram_sdp #(.W(320), .D(VDEP), .STYLE(VSTYLE)) u_v (
                .clk(clk), .we(vm_we), .wa(maddr), .wd(vm_wd), .ra(maddr), .rd(vm_rd));
        end else begin : g_novm
            assign vm_rd = '0;
        end
    endgenerate

    // ---------------------------------------------------------------- MAC pipeline
    logic        v1, f1, l1, p1;  logic [3:0] ln1;
    logic        v2, f2, l2, p2;  logic [3:0] ln2;
    logic        v3, f3, l3;
    logic        v4, f4, l4;
    logic        accdone;
    logic [7:0]  a3;   logic s3;
    logic [127:0] w3;
    logic signed [15:0] p4  [0:15];
    logic signed [31:0] acc [0:15];

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0; accdone <= 1'b0;
        end else begin
            v1 <= (st == S_ISSUE);
            v2 <= v1;  v3 <= v2;  v4 <= v3;
            accdone <= v4 && l4;
        end
        f1 <= (ci == 8'd0) && (ky == 2'd0) && (kx == 2'd0);
        l1 <= (ci == 8'(CIN - 1)) && (ky == 2'd2) && (kx == 2'd2);
        p1 <= pad;  ln1 <= lane_c;
        src_addr <= saddr_c[12:0];
        wa_r     <= {1'b0, wbase} + {1'b0, kcnt};
        f2 <= f1; l2 <= l1; p2 <= p1; ln2 <= ln1;
        f3 <= f2; l3 <= l2;
        f4 <= f3; l4 <= l3;
        a3 <= p2 ? 8'd0 : src_data[8*ln2 +: 8];
        s3 <= p2 ? 1'b0 : src_data[ln2];
        w3 <= wd_o;
        for (int k = 0; k < 16; k++) begin
            if (MULT) p4[k] <= $signed({1'b0, a3}) * $signed(w3[8*k +: 8]);
            else      p4[k] <= s3 ? $signed({{8{w3[8*k+7]}}, w3[8*k +: 8]}) : 16'sd0;
            if (v4) acc[k] <= (f4 ? 32'sd0 : acc[k]) + p4[k];
        end
    end

    // ---------------------------------------------------------------- epilogue
    function automatic logic signed [19:0] sat20(input logic signed [33:0] x);
        if (x > 34'sd524287)       return 20'sh7FFFF;
        else if (x < -34'sd524288) return 20'sh80000;
        else                       return x[19:0];
    endfunction

    logic signed [31:0] accb [0:15];
    logic        [31:0] yr   [0:15];
    logic        [63:0] prod [0:15];
    logic        [7:0]  pm   [0:15];
    logic signed [19:0] u_r  [0:15];
    logic signed [19:0] vn_r [0:15];
    logic        [15:0] ps;

    logic signed [19:0] vold_c [0:15];
    logic signed [33:0] usum_c [0:15];
    logic signed [19:0] u_c    [0:15];
    logic               s_c    [0:15];
    logic signed [33:0] vns_c  [0:15];
    logic        [63:0] osh_c  [0:15];
    logic        [7:0]  o_c    [0:15];
    always_comb begin
        for (int k = 0; k < 16; k++) begin
            vold_c[k] = first_step ? 20'sd0 : $signed(vm_rd[20*k +: 20]);
            usum_c[k] = (vold_c[k] >>> 1) + accb[k];
            u_c[k]    = sat20(usum_c[k]);
            s_c[k]    = (u_r[k] >= $signed(tm_v[k]));
            vns_c[k]  = $signed(u_r[k]) - (s_c[k] ? $signed(tm_v[k]) : 32'sd0);
            osh_c[k]  = (prod[k] + 64'd32768) >> 16;
            o_c[k]    = (osh_c[k] > 64'd255) ? 8'd255 : osh_c[k][7:0];
        end
    end

    always_comb begin
        vm_wd = '0;
        awf   = '0;
        for (int k = 0; k < 16; k++) begin
            vm_wd[20*k +: 20] = vn_r[k];
            if (IS_SNN) awf[k]        = ps[k];
            else        awf[8*k +: 8] = pm[k];
        end
    end
    assign aw_d = awf[OW-1:0];
    assign vm_we = IS_SNN && (st == S_E3);
    assign a_we  = (st == S_E4) && (sub == 2'd3);

    // ---------------------------------------------------------------- control
    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            st <= S_IDLE;
        end else begin
            case (st)
            S_IDLE: if (start) begin
                py <= '0; px <= '0; g <= '0; sub <= '0; ci <= '0; ky <= '0; kx <= '0; kcnt <= '0; wbase <= '0;
                st <= S_ISSUE;
            end
            S_ISSUE: begin
                kcnt <= kcnt + 16'd1;
                if (kx != 2'd2) kx <= kx + 2'd1;
                else begin
                    kx <= 2'd0;
                    if (ky != 2'd2) ky <= ky + 2'd1;
                    else begin
                        ky <= 2'd0;
                        if (ci != 8'(CIN - 1)) ci <= ci + 8'd1;
                        else st <= S_WAIT;
                    end
                end
            end
            S_WAIT: if (accdone) begin
                for (int k = 0; k < 16; k++) accb[k] <= acc[k] + bias_v[k];
                st <= S_E1;
            end
            S_E1: begin
                for (int k = 0; k < 16; k++) begin
                    yr[k]  <= accb[k][31] ? 32'd0 : accb[k];
                    u_r[k] <= u_c[k];
                end
                st <= S_E2;
            end
            S_E2: begin
                for (int k = 0; k < 16; k++) begin
                    prod[k] <= yr[k] * tm_v[k];
                    vn_r[k] <= sat20(vns_c[k]);
                    if (sub == 2'd0) ps[k] <= s_c[k]; else ps[k] <= ps[k] | s_c[k];
                end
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
                ci <= 8'd0; ky <= 2'd0; kx <= 2'd0; kcnt <= 16'd0;
                if (sub != 2'd3) begin
                    sub <= sub + 2'd1; st <= S_ISSUE;
                end else begin
                    sub <= 2'd0;
                    if (g != 4'(G - 1)) begin
                        g <= g + 4'd1; wbase <= wbase + 16'(NK); st <= S_ISSUE;
                    end else begin
                        g <= 4'd0; wbase <= 16'd0;
                        if (px != 5'(HO - 1)) begin
                            px <= px + 5'd1; st <= S_ISSUE;
                        end else begin
                            px <= 5'd0;
                            if (py != 5'(HO - 1)) begin
                                py <= py + 5'd1; st <= S_ISSUE;
                            end else begin
                                st <= S_IDLE; done <= 1'b1;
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
