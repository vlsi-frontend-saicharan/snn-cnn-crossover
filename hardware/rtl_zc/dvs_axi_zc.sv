// dvs_axi_zc.sv : AXI4-Lite register wrapper around dvs_net_zc (zero-skip CNN) for the Zynq PS / PYNQ.
//  0x00 CTRL   w: bit0 = start     r: bit0 busy, bit1 done
//  0x04 T      timesteps (SNN)
//  0x08 LADR   [19:0] address, [23:20] select
//  0x0C..0x18  LDATA0..3 (128-bit load word, LDATA0 = bits 31:0)
//  0x1C LDGO   any write: one load-port write with LADR/LDATA
//  0x20 CYCLES clock cycles of the last run
//  0x24 + 4k   LOGIT k (k = 0..10), signed 32-bit
//  0x50 TAPS   non-zero activation taps executed in layers 2-4 in the last run
//  0x54..0x64  LCYC1..LCYC4, LCYCF  clock cycles in layer 1..4 and the FC head
//  0x68..0x70  LTAP2..LTAP4  taps per layer
`timescale 1ns/1ps
module dvs_axi_zc #(
    parameter int CIN0   = 2,
    parameter int C1 = 16, parameter int C2 = 32, parameter int C3 = 64, parameter int C4 = 64
)(
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi, ASSOCIATED_RESET aresetn, FREQ_HZ 100000000" *)
    input  logic        aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  logic        aresetn,
    input  logic [7:0]  s_axi_awaddr,
    input  logic        s_axi_awvalid,
    output logic        s_axi_awready,
    input  logic [31:0] s_axi_wdata,
    input  logic [3:0]  s_axi_wstrb,
    input  logic        s_axi_wvalid,
    output logic        s_axi_wready,
    output logic [1:0]  s_axi_bresp,
    output logic        s_axi_bvalid,
    input  logic        s_axi_bready,
    input  logic [7:0]  s_axi_araddr,
    input  logic        s_axi_arvalid,
    output logic        s_axi_arready,
    output logic [31:0] s_axi_rdata,
    output logic [1:0]  s_axi_rresp,
    output logic        s_axi_rvalid,
    input  logic        s_axi_rready
);
    logic [31:0] r_t, r_ladr;
    logic [31:0] r_d0, r_d1, r_d2, r_d3;
    logic start_p, ldwe_p;
    logic busy, done;
    logic [31:0] cycles, taps;
    logic [11*32-1:0] logits;
    logic [5*32-1:0] lcyc;
    logic [3*32-1:0] ltaps;

    wire wr_fire = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid;
    assign s_axi_awready = wr_fire;
    assign s_axi_wready  = wr_fire;
    assign s_axi_bresp   = 2'b00;
    assign s_axi_rresp   = 2'b00;
    assign s_axi_arready = s_axi_arvalid && !s_axi_rvalid;

    always_ff @(posedge aclk) begin
        start_p <= 1'b0; ldwe_p <= 1'b0;
        if (!aresetn) begin
            s_axi_bvalid <= 1'b0; s_axi_rvalid <= 1'b0; r_t <= 32'd2; r_ladr <= 32'd0;
        end else begin
            if (wr_fire) begin
                s_axi_bvalid <= 1'b1;
                case (s_axi_awaddr[7:2])
                6'd0: start_p <= s_axi_wdata[0];
                6'd1: r_t     <= s_axi_wdata;
                6'd2: r_ladr  <= s_axi_wdata;
                6'd3: r_d0    <= s_axi_wdata;
                6'd4: r_d1    <= s_axi_wdata;
                6'd5: r_d2    <= s_axi_wdata;
                6'd6: r_d3    <= s_axi_wdata;
                6'd7: ldwe_p  <= 1'b1;
                default: ;
                endcase
            end else if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 1'b0;

            if (s_axi_arvalid && !s_axi_rvalid) begin
                s_axi_rvalid <= 1'b1;
                case (s_axi_araddr[7:2])
                6'd0: s_axi_rdata <= {30'd0, done, busy};
                6'd1: s_axi_rdata <= r_t;
                6'd2: s_axi_rdata <= r_ladr;
                6'd8: s_axi_rdata <= cycles;
                6'd20: s_axi_rdata <= taps;
                6'd21: s_axi_rdata <= lcyc[0*32 +: 32];
                6'd22: s_axi_rdata <= lcyc[1*32 +: 32];
                6'd23: s_axi_rdata <= lcyc[2*32 +: 32];
                6'd24: s_axi_rdata <= lcyc[3*32 +: 32];
                6'd25: s_axi_rdata <= lcyc[4*32 +: 32];
                6'd26: s_axi_rdata <= ltaps[0*32 +: 32];
                6'd27: s_axi_rdata <= ltaps[1*32 +: 32];
                6'd28: s_axi_rdata <= ltaps[2*32 +: 32];
                default: begin
                    if (s_axi_araddr[7:2] >= 6'd9 && s_axi_araddr[7:2] <= 6'd19)
                        s_axi_rdata <= logits[32*(s_axi_araddr[7:2] - 6'd9) +: 32];
                    else s_axi_rdata <= 32'd0;
                end
                endcase
            end else if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
        end
    end

    dvs_net_zc #(.CIN0(CIN0), .C1(C1), .C2(C2), .C3(C3), .C4(C4)) u_net (
        .clk(aclk), .rst(!aresetn), .start(start_p), .t_steps(r_t[5:0]),
        .ld_we(ldwe_p), .ld_sel(r_ladr[23:20]), .ld_addr(r_ladr[19:0]), .ld_data({r_d3, r_d2, r_d1, r_d0}),
        .busy(busy), .done(done), .cycles(cycles), .logits(logits), .taps(taps), .lcyc(lcyc), .ltaps(ltaps));
endmodule
