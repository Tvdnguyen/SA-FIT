// Input-stationary PE with one protection scheme for the whole PE, for synthesis.
//
// Cycle behaviour is that of pe_is_h; KIND as in pe_ws_p.
`timescale 1ns/1ps
`default_nettype none

module pe_is_p #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter integer KIND     = 0
) (
    input  wire                       clk,
    input  wire                       rst,
    input  wire                       in_load,
    input  wire signed [IN_BITS-1:0]  in_data,
    input  wire signed [IN_BITS-1:0]  w_in,
    input  wire signed [ACC_BITS-1:0] psum_in,
    input  wire signed [ACC_BITS-1:0] rc_min,
    input  wire signed [ACC_BITS-1:0] rc_max,
    output wire signed [IN_BITS-1:0]  w_out,
    output wire signed [ACC_BITS-1:0] psum_out,
    output wire                       err
);

    wire signed [IN_BITS-1:0]  in_q;
    wire signed [IN_BITS-1:0]  w_q;
    wire signed [ACC_BITS-1:0] psum_q;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(in_q), .b(w_in), .p(prod));

    wire signed [IN_BITS-1:0]  in_d   = rst ? {IN_BITS{1'b0}}  : (in_load ? in_data : in_q);
    wire signed [IN_BITS-1:0]  w_d    = (rst || in_load) ? {IN_BITS{1'b0}}  : w_in;
    wire signed [ACC_BITS-1:0] psum_d = (rst || in_load) ? {ACC_BITS{1'b0}} : prod + $signed(psum_in);

    generate
        if (KIND == 2) begin : g_dmr
            wire e_i, e_w, e_p;
            dreg #(.W(IN_BITS))  u_in (.clk(clk), .d(in_d),   .q(in_q),   .err(e_i));
            dreg #(.W(IN_BITS))  u_w  (.clk(clk), .d(w_d),    .q(w_q),    .err(e_w));
            dreg #(.W(ACC_BITS)) u_p  (.clk(clk), .d(psum_d), .q(psum_q), .err(e_p));
            assign err = e_i | e_w | e_p;
        end else begin : g_h
            localparam [IN_BITS-1:0]  HI = (KIND == 1) ? {IN_BITS{1'b1}}  : {IN_BITS{1'b0}};
            localparam [ACC_BITS-1:0] HP = (KIND == 1) ? {ACC_BITS{1'b1}} : {ACC_BITS{1'b0}};
            hreg #(.W(IN_BITS),  .HARD(HI)) u_in (.clk(clk), .d(in_d),   .q(in_q));
            hreg #(.W(IN_BITS),  .HARD(HI)) u_w  (.clk(clk), .d(w_d),    .q(w_q));
            hreg #(.W(ACC_BITS), .HARD(HP)) u_p  (.clk(clk), .d(psum_d), .q(psum_q));
            assign err = 1'b0;
        end
        if (KIND == 3) begin : g_icecs
            wire outside = (psum_q < rc_min) || (psum_q > rc_max);
            assign psum_out = outside ? {ACC_BITS{1'b0}} : psum_q;
        end else begin : g_pass
            assign psum_out = psum_q;
        end
    endgenerate

    assign w_out = w_q;

endmodule

`default_nettype wire
