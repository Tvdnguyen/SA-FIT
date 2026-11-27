// Input-stationary PE with per-bit hardening, for synthesis.
//
// Cycle behaviour is that of phase1_fault_library/rtl/pe/pe_is.v; the three
// registers go through hreg. H_IN, H_WT and H_ACC select the hardened bits of
// the input (in_reg), weight (w_reg) and accumulator (psum_reg) registers.

`timescale 1ns/1ps
`default_nettype none

module pe_is_h #(
    parameter integer        IN_BITS  = 8,
    parameter integer        ACC_BITS = 32,
    parameter [IN_BITS-1:0]  H_IN     = {IN_BITS{1'b0}},
    parameter [IN_BITS-1:0]  H_WT     = {IN_BITS{1'b0}},
    parameter [ACC_BITS-1:0] H_ACC    = {ACC_BITS{1'b0}}
) (
    input  wire                            clk,
    input  wire                            rst,
    input  wire                            in_load,
    input  wire signed [IN_BITS-1:0]       in_data,
    input  wire signed [IN_BITS-1:0]       w_in,
    input  wire signed [ACC_BITS-1:0]      psum_in,
    output wire signed [IN_BITS-1:0]       w_out,
    output wire signed [ACC_BITS-1:0]      psum_out
);

    wire signed [IN_BITS-1:0]  in_q;
    wire signed [IN_BITS-1:0]  w_q;
    wire signed [ACC_BITS-1:0] psum_q;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(in_q), .b(w_in), .p(prod));

    wire signed [IN_BITS-1:0]  in_d   = rst ? {IN_BITS{1'b0}}  : (in_load ? in_data : in_q);
    wire signed [IN_BITS-1:0]  w_d    = (rst || in_load) ? {IN_BITS{1'b0}}  : w_in;
    wire signed [ACC_BITS-1:0] psum_d = (rst || in_load) ? {ACC_BITS{1'b0}} : prod + $signed(psum_in);

    hreg #(.W(IN_BITS),  .HARD(H_IN))  u_in (.clk(clk), .d(in_d),   .q(in_q));
    hreg #(.W(IN_BITS),  .HARD(H_WT))  u_w  (.clk(clk), .d(w_d),    .q(w_q));
    hreg #(.W(ACC_BITS), .HARD(H_ACC)) u_p  (.clk(clk), .d(psum_d), .q(psum_q));

    assign w_out    = w_q;
    assign psum_out = psum_q;

endmodule

`default_nettype wire
