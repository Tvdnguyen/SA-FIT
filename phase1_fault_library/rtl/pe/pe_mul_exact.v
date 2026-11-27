// The PE's multiplier, as a module.
//
// Every PE used to carry the multiply inline, which left no way to put a
// different multiplier in its place. The arithmetic here is the one the gates
// check bit-exact against PyTorch: a full-precision signed product, no
// truncation. Another implementation of the same module, such as an approximate
// multiplier, replaces this file; exactly one implementation file is compiled
// into any one design, so the module name is the seam.
//
// p is ACC_BITS wide, so both operands are sign-extended to that width before
// the multiply, which is what the inline expression did in its accumulator
// context.

`timescale 1ns/1ps
`default_nettype none

module pe_mul #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire signed [IN_BITS-1:0]  a,
    input  wire signed [IN_BITS-1:0]  b,
    output wire signed [ACC_BITS-1:0] p
);

    assign p = $signed(a) * $signed(b);

endmodule

`default_nettype wire
