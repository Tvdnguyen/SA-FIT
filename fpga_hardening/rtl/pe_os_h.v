// Output-stationary PE with per-bit hardening, for synthesis.
//
// Cycle behaviour is that of phase1_fault_library/rtl/pe/pe_os.v; the three
// registers go through hreg. H_IN, H_WT and H_ACC select the hardened bits of
// the input (a_reg), weight (b_reg) and accumulator (psum_reg) registers. The
// accumulator feeds back through its own vote, so hardening it puts the voter
// on the multiply-accumulate loop.

`timescale 1ns/1ps
`default_nettype none

module pe_os_h #(
    parameter integer        IN_BITS  = 8,
    parameter integer        ACC_BITS = 32,
    parameter [IN_BITS-1:0]  H_IN     = {IN_BITS{1'b0}},
    parameter [IN_BITS-1:0]  H_WT     = {IN_BITS{1'b0}},
    parameter [ACC_BITS-1:0] H_ACC    = {ACC_BITS{1'b0}}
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

    wire signed [IN_BITS-1:0]  a_q;
    wire signed [IN_BITS-1:0]  b_q;
    wire signed [ACC_BITS-1:0] psum_q;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(a_in), .b(b_in), .p(prod));

    wire                       zero   = rst || clear;
    wire signed [IN_BITS-1:0]  a_d    = zero ? {IN_BITS{1'b0}}  : a_in;
    wire signed [IN_BITS-1:0]  b_d    = zero ? {IN_BITS{1'b0}}  : b_in;
    wire signed [ACC_BITS-1:0] psum_d = zero ? {ACC_BITS{1'b0}} : prod + $signed(psum_q);

    hreg #(.W(IN_BITS),  .HARD(H_IN))  u_a (.clk(clk), .d(a_d),    .q(a_q));
    hreg #(.W(IN_BITS),  .HARD(H_WT))  u_b (.clk(clk), .d(b_d),    .q(b_q));
    hreg #(.W(ACC_BITS), .HARD(H_ACC)) u_p (.clk(clk), .d(psum_d), .q(psum_q));

    assign a_out    = a_q;
    assign b_out    = b_q;
    assign psum_out = psum_q;

endmodule

`default_nettype wire
