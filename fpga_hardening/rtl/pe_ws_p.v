// Weight-stationary PE with one protection scheme for the whole PE, for synthesis.
//
// Cycle behaviour is that of pe_ws_h. KIND selects the scheme:
//   0  none
//   1  TMR: every flip-flop of the three registers triplicated and voted (hreg)
//   2  DMR: every flip-flop duplicated and compared (dreg); err asks for a re-run
//   3  ICECS 2025: the MAC value leaving the PE is compared with [rc_min, rc_max]
//      and the PE emits zero outside it
`timescale 1ns/1ps
`default_nettype none

module pe_ws_p #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter integer KIND     = 0
) (
    input  wire                       clk,
    input  wire                       rst,
    input  wire                       w_load,
    input  wire signed [IN_BITS-1:0]  w_in,
    input  wire signed [IN_BITS-1:0]  a_in,
    input  wire signed [ACC_BITS-1:0] psum_in,
    input  wire signed [ACC_BITS-1:0] rc_min,
    input  wire signed [ACC_BITS-1:0] rc_max,
    output wire signed [IN_BITS-1:0]  a_out,
    output wire signed [ACC_BITS-1:0] psum_out,
    output wire                       err
);

    wire signed [IN_BITS-1:0]  w_q;
    wire signed [IN_BITS-1:0]  a_q;
    wire signed [ACC_BITS-1:0] psum_q;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(a_in), .b(w_q), .p(prod));

    wire signed [IN_BITS-1:0]  w_d    = rst ? {IN_BITS{1'b0}}  : (w_load ? w_in : w_q);
    wire signed [IN_BITS-1:0]  a_d    = (rst || w_load) ? {IN_BITS{1'b0}}  : a_in;
    wire signed [ACC_BITS-1:0] psum_d = (rst || w_load) ? {ACC_BITS{1'b0}} : prod + $signed(psum_in);

    generate
        if (KIND == 2) begin : g_dmr
            wire e_w, e_a, e_p;
            dreg #(.W(IN_BITS))  u_w (.clk(clk), .d(w_d),    .q(w_q),    .err(e_w));
            dreg #(.W(IN_BITS))  u_a (.clk(clk), .d(a_d),    .q(a_q),    .err(e_a));
            dreg #(.W(ACC_BITS)) u_p (.clk(clk), .d(psum_d), .q(psum_q), .err(e_p));
            assign err = e_w | e_a | e_p;
        end else begin : g_h
            localparam [IN_BITS-1:0]  HI = (KIND == 1) ? {IN_BITS{1'b1}}  : {IN_BITS{1'b0}};
            localparam [ACC_BITS-1:0] HP = (KIND == 1) ? {ACC_BITS{1'b1}} : {ACC_BITS{1'b0}};
            hreg #(.W(IN_BITS),  .HARD(HI)) u_w (.clk(clk), .d(w_d),    .q(w_q));
            hreg #(.W(IN_BITS),  .HARD(HI)) u_a (.clk(clk), .d(a_d),    .q(a_q));
            hreg #(.W(ACC_BITS), .HARD(HP)) u_p (.clk(clk), .d(psum_d), .q(psum_q));
            assign err = 1'b0;
        end
        if (KIND == 3) begin : g_icecs
            wire outside = (psum_q < rc_min) || (psum_q > rc_max);
            assign psum_out = outside ? {ACC_BITS{1'b0}} : psum_q;
        end else begin : g_pass
            assign psum_out = psum_q;
        end
    endgenerate

    assign a_out = a_q;

endmodule

`default_nettype wire
