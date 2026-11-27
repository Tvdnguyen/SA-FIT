// Input-Stationary PE with register TMR and single-event injection, for the
// Monte Carlo campaign on hardened arrays.
//
// Ports, reset, load and compute are those of pe_is_mfault.v, plus `copy`.
// Each register is held in three flip-flop copies and read through a bitwise
// majority vote, as in the hreg-based pe_is_h.v: the vote is what the
// multiplier, w_out, psum_out and the next state of the held input see, so a
// copy that differs from the other two is outvoted and, for the held input,
// rewritten from the vote at the next edge.
//
// An upset (inj high) strikes copy `copy` of each register whose mask is
// non-zero (m0 in_reg, m1 w_reg, m2 psum_reg): that copy stores its next state
// XOR the mask, the other two store the plain next state, and the in_load and
// reset edges drop the mask, as in pe_is_mfault.v. That PE feeds the
// multiplier with in_reg ^ m0 at the strike edge; here the vote over the three
// copies, the struck one XOR m0, takes its place, which keeps the timing
// convention and leaves the clean input. copy = 3 strikes no copy. The
// transient s_en[1]/s1 replaces w_in ahead of the three w_reg copies, so the
// vote does not mask it.

`timescale 1ns/1ps
`default_nettype none

module pe_is_mfault_tmr #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                            clk,
    input  wire                            rst,
    input  wire                            in_load,
    input  wire signed [IN_BITS-1:0]       in_data,
    input  wire signed [IN_BITS-1:0]       w_in,
    input  wire signed [ACC_BITS-1:0]      psum_in,
    output wire signed [IN_BITS-1:0]       w_out,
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
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  in_reg0;
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  in_reg1;
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  in_reg2;
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  w_reg0;
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  w_reg1;
    (* dont_touch = "true" *) reg signed [IN_BITS-1:0]  w_reg2;
    (* dont_touch = "true" *) reg signed [ACC_BITS-1:0] psum_reg0;
    (* dont_touch = "true" *) reg signed [ACC_BITS-1:0] psum_reg1;
    (* dont_touch = "true" *) reg signed [ACC_BITS-1:0] psum_reg2;

    wire inj0 = inj && (copy == 2'd0);
    wire inj1 = inj && (copy == 2'd1);
    wire inj2 = inj && (copy == 2'd2);

    wire [IN_BITS-1:0]  mask_in0 = inj0 ? m0 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_in1 = inj1 ? m0 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_in2 = inj2 ? m0 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_w0  = inj0 ? m1 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_w1  = inj1 ? m1 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_w2  = inj2 ? m1 : {IN_BITS{1'b0}};
    wire [ACC_BITS-1:0] mask_p0  = inj0 ? m2 : {ACC_BITS{1'b0}};
    wire [ACC_BITS-1:0] mask_p1  = inj1 ? m2 : {ACC_BITS{1'b0}};
    wire [ACC_BITS-1:0] mask_p2  = inj2 ? m2 : {ACC_BITS{1'b0}};

    // The held input is read copy by copy as the plain PE reads in_reg: XOR its mask.
    wire [IN_BITS-1:0]  in_e0 = in_reg0 ^ mask_in0;
    wire [IN_BITS-1:0]  in_e1 = in_reg1 ^ mask_in1;
    wire [IN_BITS-1:0]  in_e2 = in_reg2 ^ mask_in2;

    wire signed [IN_BITS-1:0]  in_q;
    wire signed [IN_BITS-1:0]  w_q;
    wire signed [ACC_BITS-1:0] psum_q;

    assign in_q   = (in_e0 & in_e1) | (in_e1 & in_e2) | (in_e0 & in_e2);  // VOTER
    assign w_q    = (w_reg0 & w_reg1) | (w_reg1 & w_reg2) | (w_reg0 & w_reg2);  // VOTER
    assign psum_q = (psum_reg0 & psum_reg1) | (psum_reg1 & psum_reg2) | (psum_reg0 & psum_reg2);  // VOTER

    assign w_out    = w_q;
    assign psum_out = psum_q;

    wire signed [IN_BITS-1:0]  w_eff = (inj && s_en[1]) ? s1 : w_in;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(in_q), .b(w_eff), .p(prod));

    wire signed [ACC_BITS-1:0] mac = prod + $signed(psum_in);

    always @(posedge clk) begin
        if (rst) begin
            in_reg0   <= {IN_BITS{1'b0}};
            in_reg1   <= {IN_BITS{1'b0}};
            in_reg2   <= {IN_BITS{1'b0}};
            w_reg0    <= {IN_BITS{1'b0}};
            w_reg1    <= {IN_BITS{1'b0}};
            w_reg2    <= {IN_BITS{1'b0}};
            psum_reg0 <= {ACC_BITS{1'b0}};
            psum_reg1 <= {ACC_BITS{1'b0}};
            psum_reg2 <= {ACC_BITS{1'b0}};
        end else if (in_load) begin
            in_reg0   <= in_data;
            in_reg1   <= in_data;
            in_reg2   <= in_data;
            w_reg0    <= {IN_BITS{1'b0}};
            w_reg1    <= {IN_BITS{1'b0}};
            w_reg2    <= {IN_BITS{1'b0}};
            psum_reg0 <= {ACC_BITS{1'b0}};
            psum_reg1 <= {ACC_BITS{1'b0}};
            psum_reg2 <= {ACC_BITS{1'b0}};
        end else begin
            in_reg0   <= in_q ^ mask_in0;
            in_reg1   <= in_q ^ mask_in1;
            in_reg2   <= in_q ^ mask_in2;
            w_reg0    <= w_eff ^ mask_w0;
            w_reg1    <= w_eff ^ mask_w1;
            w_reg2    <= w_eff ^ mask_w2;
            psum_reg0 <= mac ^ mask_p0;
            psum_reg1 <= mac ^ mask_p1;
            psum_reg2 <= mac ^ mask_p2;
        end
    end

endmodule

`default_nettype wire
