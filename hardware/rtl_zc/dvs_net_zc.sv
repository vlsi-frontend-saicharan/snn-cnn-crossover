// dvs_net_zc.sv : CNN only, layers 2-4 event-driven (conv_layer_zc).  Same integers as dvs_net (IS_SNN=0) plus 'taps' and per-layer counters.
// (original header) dvs_net.sv : full DVS128 network (4 x conv-pool + FC), one instance per kind (CNN / SNN) and width.
// Weights, biases, thresholds/multipliers, FC and the input frame are written through the load port
// (ld_sel: 1-4 weights, 5-8 bias, 9-12 thr (SNN) or mult (CNN), 13 fc weights, 14 fc bias, 15 input bytes: 16 per word).
// SNN: t_steps timesteps per sample (runtime).  CNN: one pass.  logits = integer logits of hwgolden.py.
`timescale 1ns/1ps
module dvs_net_zc #(
    parameter int CIN0   = 2,
    parameter int C1 = 16, parameter int C2 = 32, parameter int C3 = 64, parameter int C4 = 64
)(
    input  logic         clk,
    input  logic         rst,
    input  logic         start,
    input  logic [5:0]   t_steps,
    input  logic         ld_we,
    input  logic [3:0]   ld_sel,
    input  logic [19:0]  ld_addr,
    input  logic [127:0] ld_data,
    output logic         busy,
    output logic         done,
    output logic [31:0]  cycles,
    output logic [11*32-1:0] logits,
    output logic [31:0]  taps,           // non-zero activation taps executed in layers 2-4 since the start of the sample
    output logic [5*32-1:0] lcyc,        // clock cycles spent in layer 1, 2, 3, 4 and the FC head (lane k = bits 32k+31:32k)
    output logic [3*32-1:0] ltaps        // taps of layers 2, 3, 4
);
    localparam string VS = (C1 == 16) ? "ultra" : "auto";   // size S: membranes in UltraRAM, same structure as M/L layer 1
    localparam bit IS_SNN = 1'b0;
    // input frame memory: bytes [t][c][y][x], 16 bytes per word
    logic [12:0]  a1_addr;
    logic [127:0] in_rd;
    ram_sdp #(.W(128), .D(8192)) u_in (
        .clk(clk), .we(ld_we && ld_sel == 4'd15), .wa(ld_addr[16:0]), .wd(ld_data), .ra({4'b0, a1_addr}), .rd(in_rd));

    logic [5:0] t;
    logic       first_step;
    assign first_step = (t == 6'd0);

    logic s1, s2, s3, s4, sf, d1, d2, d3, d4, df, clr;
    logic [12:0] a2_addr, a3_addr, a4_addr, f_addr;
    logic [127:0] r1, r2, r3, r4;
    logic [31:0]  tp2, tp3, tp4;
    assign taps = tp2 + tp3 + tp4;
    assign ltaps = {tp4, tp3, tp2};
    logic [31:0] lc1, lc2, lc3, lc4, lcf;
    assign lcyc = {lcf, lc4, lc3, lc2, lc1};

    conv_layer #(.LID(1), .CIN(CIN0), .COUT(C1), .HIN(48), .IS_SNN(IS_SNN), .FIRST(1'b1), .VSTYLE(VS)) u_l1 (
        .clk(clk), .rst(rst), .start(s1), .first_step(first_step), .t_idx(IS_SNN ? t : 6'd0),
        .ld_we(ld_we), .ld_sel(ld_sel), .ld_addr(ld_addr), .ld_data(ld_data),
        .src_addr(a1_addr), .src_data(in_rd), .o_ra(a2_addr), .o_rd(r1), .done(d1));
    conv_layer_zc #(.LID(2), .CIN(C1), .COUT(C2), .HIN(24)) u_l2 (
        .clk(clk), .rst(rst), .start(s2), .first_step(first_step), .clr_cnt(clr),
        .ld_we(ld_we), .ld_sel(ld_sel), .ld_addr(ld_addr), .ld_data(ld_data),
        .src_addr(a2_addr), .src_data(r1), .o_ra(a3_addr), .o_rd(r2), .done(d2), .taps(tp2));
    conv_layer_zc #(.LID(3), .CIN(C2), .COUT(C3), .HIN(12)) u_l3 (
        .clk(clk), .rst(rst), .start(s3), .first_step(first_step), .clr_cnt(clr),
        .ld_we(ld_we), .ld_sel(ld_sel), .ld_addr(ld_addr), .ld_data(ld_data),
        .src_addr(a3_addr), .src_data(r2), .o_ra(a4_addr), .o_rd(r3), .done(d3), .taps(tp3));
    conv_layer_zc #(.LID(4), .CIN(C3), .COUT(C4), .HIN(6)) u_l4 (
        .clk(clk), .rst(rst), .start(s4), .first_step(first_step), .clr_cnt(clr),
        .ld_we(ld_we), .ld_sel(ld_sel), .ld_addr(ld_addr), .ld_data(ld_data),
        .src_addr(a4_addr), .src_data(r3), .o_ra(f_addr), .o_rd(r4), .done(d4), .taps(tp4));
    fc_head #(.C4(C4), .IS_SNN(IS_SNN)) u_fc (
        .clk(clk), .rst(rst), .start(sf), .clr(clr),
        .ld_we(ld_we), .ld_sel(ld_sel), .ld_addr(ld_addr), .ld_data(ld_data),
        .a_addr(f_addr), .a_data(r4), .logits(logits), .done(df));

    typedef enum logic [3:0] {T_IDLE, T_S1, T_W1, T_S2, T_W2, T_S3, T_W3, T_S4, T_W4, T_SF, T_WF, T_FIN} tst_t;
    tst_t tst;
    logic [5:0] tend;

    always_ff @(posedge clk) begin
        s1 <= 1'b0; s2 <= 1'b0; s3 <= 1'b0; s4 <= 1'b0; sf <= 1'b0; clr <= 1'b0;
        if (rst) begin
            tst <= T_IDLE; busy <= 1'b0; done <= 1'b0; cycles <= 32'd0; t <= 6'd0;
            lc1 <= 32'd0; lc2 <= 32'd0; lc3 <= 32'd0; lc4 <= 32'd0; lcf <= 32'd0;
        end else begin
            if (busy) cycles <= cycles + 32'd1;
            if (tst == T_S1 || tst == T_W1) lc1 <= lc1 + 32'd1;
            if (tst == T_S2 || tst == T_W2) lc2 <= lc2 + 32'd1;
            if (tst == T_S3 || tst == T_W3) lc3 <= lc3 + 32'd1;
            if (tst == T_S4 || tst == T_W4) lc4 <= lc4 + 32'd1;
            if (tst == T_SF || tst == T_WF) lcf <= lcf + 32'd1;
            case (tst)
            T_IDLE: if (start) begin
                t <= 6'd0; tend <= IS_SNN ? t_steps : 6'd1; clr <= 1'b1;
                busy <= 1'b1; done <= 1'b0; cycles <= 32'd0; tst <= T_S1;
                lc1 <= 32'd0; lc2 <= 32'd0; lc3 <= 32'd0; lc4 <= 32'd0; lcf <= 32'd0;
            end
            T_S1: begin s1 <= 1'b1; tst <= T_W1; end
            T_W1: if (d1) tst <= T_S2;
            T_S2: begin s2 <= 1'b1; tst <= T_W2; end
            T_W2: if (d2) tst <= T_S3;
            T_S3: begin s3 <= 1'b1; tst <= T_W3; end
            T_W3: if (d3) tst <= T_S4;
            T_S4: begin s4 <= 1'b1; tst <= T_W4; end
            T_W4: if (d4) tst <= T_SF;
            T_SF: begin sf <= 1'b1; tst <= T_WF; end
            T_WF: if (df) begin
                if (t + 6'd1 >= tend) tst <= T_FIN;
                else begin t <= t + 6'd1; tst <= T_S1; end
            end
            T_FIN: begin busy <= 1'b0; done <= 1'b1; tst <= T_IDLE; end
            default: tst <= T_IDLE;
            endcase
        end
    end
endmodule
