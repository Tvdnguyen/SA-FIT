// Output-Stationary PE.
//
// Single always block (legacy pitfall 1).
//
// Stationary register: `psum_reg` -- accumulates one element of C[r][c] over
// many cycles. No external psum_in port: the running sum is purely local.
// Streaming registers: `a_reg` forwards activation RIGHT to PE[r][c+1];
//                      `b_reg` forwards weight DOWN to PE[r+1][c].
//
// Behavior:
//   - rst (sync, active high): clear all registers.
//   - clear=1: synchronously zero psum_reg (and the pipeline regs) so a fresh
//              tile can start without a full rst. Used between back-to-back
//              SA passes when iverilog binary is reused.
//   - clear=0 (compute): forward a_in to a_reg (right next cycle);
//                        forward b_in to b_reg (down next cycle);
//                        psum_reg <= a_in * b_in + psum_reg  (local MAC).

`timescale 1ns/1ps
`default_nettype none

module pe_os #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                            clk,
    input  wire                            rst,
    input  wire                            clear,
    input  wire signed [IN_BITS-1:0]       a_in,
    input  wire signed [IN_BITS-1:0]       b_in,
    output wire signed [IN_BITS-1:0]       a_out,
    output wire signed [IN_BITS-1:0]       b_out,
    output wire signed [ACC_BITS-1:0]      psum_out
);

    reg signed [IN_BITS-1:0]  a_reg;
    reg signed [IN_BITS-1:0]  b_reg;
    reg signed [ACC_BITS-1:0] psum_reg;

    assign a_out    = a_reg;
    assign b_out    = b_reg;
    assign psum_out = psum_reg;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(a_in), .b(b_in), .p(prod));

    always @(posedge clk) begin
        if (rst || clear) begin
            a_reg    <= {IN_BITS{1'b0}};
            b_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else begin
            a_reg    <= a_in;
            b_reg    <= b_in;
            psum_reg <= prod + $signed(psum_reg);
        end
    end

endmodule

`default_nettype wire
