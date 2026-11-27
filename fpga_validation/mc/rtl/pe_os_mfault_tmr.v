// Output-Stationary PE with register TMR and single-event injection, for the
// Monte Carlo campaign on hardened arrays.
//
// Ports, reset, clear and compute are those of pe_os_mfault.v, plus `copy`.
// Each register is held in three flip-flop copies and read through a bitwise
// majority vote, as in the hreg-based pe_os_h.v: the vote is what a_out,
// b_out, psum_out and the accumulator feedback see. The next accumulator is
// computed from the vote, so a flipped accumulator copy is rewritten from the
// vote at the next edge.
//
// An upset (inj high) strikes copy `copy` of each register whose mask is
// non-zero (m0 a_reg, m1 b_reg, m2 psum_reg): that copy stores its next state
// XOR the mask, the other two store the plain next state, and the clear and
// reset edges drop the mask, as in pe_os_mfault.v. The multiplier reads the
// operand wires, not a register, so no vote stands in front of it. copy = 3
// strikes no copy. The transients s_en/s0/s1 replace a_in and b_in ahead of
// the copies, so the vote does not mask them.

`timescale 1ns/1ps
`default_nettype none

module pe_os_mfault_tmr #(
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
    output wire signed [ACC_BITS-1:0]      psum_out,

    input  wire                            inj,
    input  wire        [IN_BITS-1:0]       m0,
    input  wire        [IN_BITS-1:0]       m1,
    input  wire        [ACC_BITS-1:0]      m2,
    input  wire        [1:0]               s_en,
    input  wire signed [IN_BITS-1:0]       s0,
    input  wire signed [IN_BITS-1:0]       s1,
    input  wire        [1:0]               copy
);

    // DONT_TOUCH keeps the copies as separate fabric flip-flops, as in hreg.
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  a_reg0;
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  a_reg1;
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  a_reg2;
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  b_reg0;
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  b_reg1;
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  b_reg2;
    (* dont_touch = "true" *) reg signed [ACC_BITS-1:0] psum_reg0;
    (* dont_touch = "true" *) reg signed [ACC_BITS-1:0] psum_reg1;
    (* dont_touch = "true" *) reg signed [ACC_BITS-1:0] psum_reg2;

    wire inj0 = inj && (copy == 2'd0);
    wire inj1 = inj && (copy == 2'd1);
    wire inj2 = inj && (copy == 2'd2);

    wire [IN_BITS-1:0]  mask_a0 = inj0 ? m0 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_a1 = inj1 ? m0 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_a2 = inj2 ? m0 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_b0 = inj0 ? m1 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_b1 = inj1 ? m1 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_b2 = inj2 ? m1 : {IN_BITS{1'b0}};
    wire [ACC_BITS-1:0] mask_p0 = inj0 ? m2 : {ACC_BITS{1'b0}};
    wire [ACC_BITS-1:0] mask_p1 = inj1 ? m2 : {ACC_BITS{1'b0}};
    wire [ACC_BITS-1:0] mask_p2 = inj2 ? m2 : {ACC_BITS{1'b0}};

    wire signed [IN_BITS-1:0]  a_q;
    wire signed [IN_BITS-1:0]  b_q;
    wire signed [ACC_BITS-1:0] psum_q;

    assign a_q    = (a_reg0 & a_reg1) | (a_reg1 & a_reg2) | (a_reg0 & a_reg2);  // VOTER
    assign b_q    = (b_reg0 & b_reg1) | (b_reg1 & b_reg2) | (b_reg0 & b_reg2);  // VOTER
    assign psum_q = (psum_reg0 & psum_reg1) | (psum_reg1 & psum_reg2) | (psum_reg0 & psum_reg2);  // VOTER

    assign a_out    = a_q;
    assign b_out    = b_q;
    assign psum_out = psum_q;

    wire signed [IN_BITS-1:0]  a_eff = (inj && s_en[0]) ? s0 : a_in;
    wire signed [IN_BITS-1:0]  b_eff = (inj && s_en[1]) ? s1 : b_in;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(a_eff), .b(b_eff), .p(prod));

    wire signed [ACC_BITS-1:0] mac = prod + $signed(psum_q);

    always @(posedge clk) begin
        if (rst || clear) begin
            a_reg0    <= {IN_BITS{1'b0}};
            a_reg1    <= {IN_BITS{1'b0}};
            a_reg2    <= {IN_BITS{1'b0}};
            b_reg0    <= {IN_BITS{1'b0}};
            b_reg1    <= {IN_BITS{1'b0}};
            b_reg2    <= {IN_BITS{1'b0}};
            psum_reg0 <= {ACC_BITS{1'b0}};
            psum_reg1 <= {ACC_BITS{1'b0}};
            psum_reg2 <= {ACC_BITS{1'b0}};
        end else begin
            a_reg0    <= a_eff ^ mask_a0;
            a_reg1    <= a_eff ^ mask_a1;
            a_reg2    <= a_eff ^ mask_a2;
            b_reg0    <= b_eff ^ mask_b0;
            b_reg1    <= b_eff ^ mask_b1;
            b_reg2    <= b_eff ^ mask_b2;
            psum_reg0 <= mac ^ mask_p0;
            psum_reg1 <= mac ^ mask_p1;
            psum_reg2 <= mac ^ mask_p2;
        end
    end

endmodule

`default_nettype wire
