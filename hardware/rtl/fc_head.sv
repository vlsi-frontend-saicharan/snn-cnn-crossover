// fc_head.sv : FC(C4*9 -> 11) on the pooled output of layer 4.  Input index i = c*9 + (y*3+x).
// logits += sum_i a_i * w[:,i]  (+ fc bias once per call).  clr zeroes the accumulators (start of a sample).
`timescale 1ns/1ps
module fc_head #(
    parameter int C4     = 64,
    parameter bit IS_SNN = 1'b0
)(
    input  logic         clk,
    input  logic         rst,
    input  logic         start,
    input  logic         clr,
    input  logic         ld_we,
    input  logic [3:0]   ld_sel,
    input  logic [19:0]  ld_addr,
    input  logic [127:0] ld_data,
    output logic [12:0]  a_addr,
    input  logic [127:0] a_data,
    output logic [11*32-1:0] logits,
    output logic         done
);
    localparam int G4 = C4 / 16;
    localparam int NI = C4 * 9;

    logic [87:0] fw_o;
    logic [16:0] fwa_r;
    ram_sdp #(.W(88), .D(NI)) u_fw (
        .clk(clk), .we(ld_we && ld_sel == 4'd13), .wa(ld_addr[16:0]), .wd(ld_data[87:0]), .ra(fwa_r), .rd(fw_o));

    logic signed [31:0] fcb [0:10];
    always_ff @(posedge clk)
        if (ld_we && ld_sel == 4'd14 && ld_addr[3:0] < 4'd11) fcb[ld_addr[3:0]] <= ld_data[31:0];

    typedef enum logic [1:0] {S_IDLE, S_RUN, S_DRAIN} st_t;
    st_t st;
    logic [3:0] p, g, lane;
    logic [7:0] ii;
    logic [16:0] iw;
    always_comb begin
        ii = {g, lane};                       // channel index c = g*16 + lane
        iw = 17'({ii, 3'b000}) + 17'(ii) + 17'(p);   // c*9 + p
    end

    logic v1, l1, v2, l2, v3, l3, v4, l4, fin;
    logic [3:0] ln1, ln2;
    logic [7:0] a3;
    logic [87:0] w3;
    logic signed [15:0] p4 [0:10];
    logic signed [31:0] lg [0:10];

    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            st <= S_IDLE; v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0; fin <= 1'b0;
        end else begin
            v1 <= (st == S_RUN);
            l1 <= (lane == 4'd15) && (g == 4'(G4 - 1)) && (p == 4'd8);
            ln1 <= lane;
            a_addr <= 13'(p) * 13'(G4) + 13'(g);
            fwa_r  <= iw;
            v2 <= v1; l2 <= l1; ln2 <= ln1;
            a3 <= IS_SNN ? {7'b0, a_data[ln2]} : a_data[8*ln2 +: 8];
            w3 <= fw_o;
            v3 <= v2; l3 <= l2;
            v4 <= v3; l4 <= l3;
            fin <= v4 && l4;
            for (int k = 0; k < 11; k++) begin
                if (IS_SNN) p4[k] <= a3[0] ? $signed({{8{w3[8*k+7]}}, w3[8*k +: 8]}) : 16'sd0;
                else        p4[k] <= $signed({1'b0, a3}) * $signed(w3[8*k +: 8]);
            end
            case (st)
            S_IDLE: if (start) begin p <= 4'd0; g <= 4'd0; lane <= 4'd0; st <= S_RUN; end
            S_RUN: begin
                lane <= lane + 4'd1;
                if (lane == 4'd15) begin
                    lane <= 4'd0;
                    if (g == 4'(G4 - 1)) begin
                        g <= 4'd0;
                        if (p == 4'd8) st <= S_DRAIN; else p <= p + 4'd1;
                    end else g <= g + 4'd1;
                end
            end
            S_DRAIN: if (done) st <= S_IDLE;
            default: st <= S_IDLE;
            endcase
        end
        // accumulators (not reset: cleared by clr)
        for (int k = 0; k < 11; k++) begin
            if (clr)        lg[k] <= 32'sd0;
            else if (fin)   lg[k] <= lg[k] + fcb[k];
            else if (v4)    lg[k] <= lg[k] + p4[k];
        end
        if (fin) done <= 1'b1;
    end

    genvar k;
    generate for (k = 0; k < 11; k++) begin : g_o
        assign logits[32*k +: 32] = lg[k];
    end endgenerate
endmodule
