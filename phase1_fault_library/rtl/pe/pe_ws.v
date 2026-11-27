// Weight-Stationary PE.
//
// Single always block (legacy pitfall 1: splitting interdependent register
// updates into multiple always blocks corrupts spatial fault propagation
// timing). Parameterized signed-integer arithmetic.
//
// Behavior:
//   - rst (sync, active high): clear all registers.
//   - w_load=1: latch w_in into w_reg. Clear a_reg + psum_reg so the next
//               compute phase starts with deterministic state regardless of
//               whether this PE was previously running another tile.
//   - w_load=0 (compute): forward a_in to a_reg (right neighbor next cycle);
//                         compute a_in * w_reg + psum_in, latch into psum_reg
//                         (forwarded down next cycle).

`timescale 1ns/1ps
`default_nettype none

module pe_ws #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                            clk,
    input  wire                            rst,
    input  wire                            w_load,
    input  wire signed [IN_BITS-1:0]       w_in,
    input  wire signed [IN_BITS-1:0]       a_in,
    input  wire signed [ACC_BITS-1:0]      psum_in,
    output wire signed [IN_BITS-1:0]       a_out,
    output wire signed [ACC_BITS-1:0]      psum_out
);

    reg signed [IN_BITS-1:0]  w_reg;
    reg signed [IN_BITS-1:0]  a_reg;
    reg signed [ACC_BITS-1:0] psum_reg;

    assign a_out    = a_reg;
    assign psum_out = psum_reg;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(a_in), .b(w_reg), .p(prod));

    always @(posedge clk) begin
        if (rst) begin
            w_reg    <= {IN_BITS{1'b0}};
            a_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else if (w_load) begin
            w_reg    <= w_in;
            a_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else begin
            a_reg    <= a_in;
            psum_reg <= prod + $signed(psum_in);
        end
    end

endmodule

`default_nettype wire
