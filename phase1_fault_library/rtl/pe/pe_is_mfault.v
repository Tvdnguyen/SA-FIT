// Input-Stationary PE with single-event multi-register injection.
//
// One event, one cycle: when `inj` is high the PE applies an XOR mask to each
// of its three registers (m0 -> in_reg, m1 -> w_reg, m2 -> psum_reg) and, if
// s_en[1] is set, replaces the incoming weight wire w_in by s1 for that cycle.
// The wire replacement models a single-event transient on w_in that the
// multiplier reads and w_reg latches in the same cycle, so one strike corrupts
// psum_reg (through the product) and w_reg together. s_en[0] is unused here:
// in_data is a load-only path in IS.
//
// Register semantics follow pe_is_faulty.v: in_reg keeps a stored flip until
// the next in_load and the strike-cycle MAC consumes it, w_reg and psum_reg are
// rewritten from independent sources on the next compute cycle. With inj low
// the PE is bit-identical to pe_is.v; with one MSB mask it is bit-identical to
// pe_is_faulty.v.

`timescale 1ns/1ps
`default_nettype none

module pe_is_mfault #(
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
    input  wire signed [IN_BITS-1:0]       s1
);

    reg signed [IN_BITS-1:0]  in_reg;
    reg signed [IN_BITS-1:0]  w_reg;
    reg signed [ACC_BITS-1:0] psum_reg;

    assign w_out    = w_reg;
    assign psum_out = psum_reg;

    wire [IN_BITS-1:0]  mask_in = inj ? m0 : {IN_BITS{1'b0}};
    wire [IN_BITS-1:0]  mask_w  = inj ? m1 : {IN_BITS{1'b0}};
    wire [ACC_BITS-1:0] mask_p  = inj ? m2 : {ACC_BITS{1'b0}};

    wire signed [IN_BITS-1:0]  in_eff = in_reg ^ mask_in;
    wire signed [IN_BITS-1:0]  w_eff  = (inj && s_en[1]) ? s1 : w_in;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(in_eff), .b(w_eff), .p(prod));

    wire signed [ACC_BITS-1:0] mac = prod + $signed(psum_in);

    always @(posedge clk) begin
        if (rst) begin
            in_reg   <= {IN_BITS{1'b0}};
            w_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else if (in_load) begin
            in_reg   <= in_data;
            w_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else begin
            in_reg   <= in_reg ^ mask_in;
            w_reg    <= w_eff ^ mask_w;
            psum_reg <= mac ^ mask_p;
        end
    end

endmodule

`default_nettype wire
