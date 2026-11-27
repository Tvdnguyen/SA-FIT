// Input-Stationary PE.
//
// Single always block (legacy pitfall 1).
//
// Stationary register: `in_reg` — holds one element of the activation tensor
// A across an entire compute pass.
// Streaming registers: `w_reg` forwards the weight DOWN to PE[r+1][c];
//                      `psum_reg` forwards the partial sum RIGHT to PE[r][c+1].
//
// Behavior:
//   - rst (sync, active high): clear all registers.
//   - in_load=1: latch in_data into in_reg; clear w_reg + psum_reg so the
//                next compute phase starts with deterministic state.
//   - in_load=0 (compute): forward w_in to w_reg (down next cycle);
//                          compute in_reg * w_in + psum_in, latch into psum_reg
//                          (forwarded right next cycle).

`timescale 1ns/1ps
`default_nettype none

module pe_is #(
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
    output wire signed [ACC_BITS-1:0]      psum_out
);

    reg signed [IN_BITS-1:0]  in_reg;
    reg signed [IN_BITS-1:0]  w_reg;
    reg signed [ACC_BITS-1:0] psum_reg;

    assign w_out    = w_reg;
    assign psum_out = psum_reg;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(in_reg), .b(w_in), .p(prod));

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
            w_reg    <= w_in;
            psum_reg <= prod + $signed(psum_in);
        end
    end

endmodule

`default_nettype wire
