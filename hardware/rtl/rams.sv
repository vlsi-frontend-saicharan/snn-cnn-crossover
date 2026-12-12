// rams.sv : simple dual-port RAM (one write port, one synchronous read port, same clock).
// STYLE "auto": UltraRAM when the array is larger than 1.1 Mbit, otherwise block RAM.
`timescale 1ns/1ps
module ram_sdp #(
    parameter int W = 128,
    parameter int D = 1024,
    parameter string STYLE = "auto"
)(
    input  logic          clk,
    input  logic          we,
    input  logic [16:0]   wa,
    input  logic [W-1:0]  wd,
    input  logic [16:0]   ra,
    output logic [W-1:0]  rd
);
    localparam int AB  = (D < 64) ? 6 : $clog2(D);
    localparam int DEP = 1 << AB;   // power-of-two depth: no partial address range for the tools to trim
    localparam bit ULTRA = (STYLE == "ultra") || ((STYLE == "auto") && (W * D > 1100000));
    generate
        if (ULTRA) begin : g_u
            (* ram_style = "ultra" *) logic [W-1:0] m [0:DEP-1];
            always_ff @(posedge clk) begin
                if (we) m[wa[AB-1:0]] <= wd;
                rd <= m[ra[AB-1:0]];
            end
        end else begin : g_b
            (* ram_style = "block" *) logic [W-1:0] m [0:DEP-1];
            always_ff @(posedge clk) begin
                if (we) m[wa[AB-1:0]] <= wd;
                rd <= m[ra[AB-1:0]];
            end
        end
    endgenerate
endmodule
