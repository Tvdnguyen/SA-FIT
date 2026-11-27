// Weight-stationary array of pe_ws_h, for synthesis.
//
// Ports and dataflow are those of phase1_fault_library/rtl/sa/sa_ws.v.
// HMASK carries 48 bits per PE in the layout of the protection masks: for the
// PE at index i = r*PE_COLS + c, bits [48i, 48i+7] select input bits 0-7,
// [48i+8, 48i+15] weight bits 0-7, and [48i+16, 48i+47] accumulator bits 0-31.

`timescale 1ns/1ps
`default_nettype none

module sa_ws_h #(
    parameter integer PE_ROWS  = 4,
    parameter integer PE_COLS  = 4,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter [PE_ROWS*PE_COLS*(2*IN_BITS+ACC_BITS)-1:0] HMASK =
        {(PE_ROWS*PE_COLS*(2*IN_BITS+ACC_BITS)){1'b0}}
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          w_load,
    input  wire signed [PE_ROWS*PE_COLS*IN_BITS-1:0]     w_bus,
    input  wire signed [PE_ROWS*IN_BITS-1:0]             a_bus,
    output wire signed [PE_COLS*ACC_BITS-1:0]            psum_bus
);

    localparam integer HW = 2 * IN_BITS + ACC_BITS;

    wire signed [IN_BITS-1:0]  a_horz   [0:PE_ROWS-1][0:PE_COLS];
    wire signed [ACC_BITS-1:0] psum_vert[0:PE_ROWS][0:PE_COLS-1];

    genvar r, c;
    generate
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_a_in
            assign a_horz[r][0] = $signed(a_bus[(r+1)*IN_BITS-1 -: IN_BITS]);
        end
        for (c = 0; c < PE_COLS; c = c + 1) begin : g_psum_in
            assign psum_vert[0][c] = {ACC_BITS{1'b0}};
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_row
            for (c = 0; c < PE_COLS; c = c + 1) begin : g_col
                pe_ws_h #(
                    .IN_BITS (IN_BITS),
                    .ACC_BITS(ACC_BITS),
                    .H_IN    (HMASK[(r*PE_COLS + c)*HW             +: IN_BITS]),
                    .H_WT    (HMASK[(r*PE_COLS + c)*HW + IN_BITS   +: IN_BITS]),
                    .H_ACC   (HMASK[(r*PE_COLS + c)*HW + 2*IN_BITS +: ACC_BITS])
                ) pe_inst (
                    .clk(clk),
                    .rst(rst),
                    .w_load(w_load),
                    .w_in   ($signed(w_bus[(r*PE_COLS + c + 1)*IN_BITS-1 -: IN_BITS])),
                    .a_in   (a_horz[r][c]),
                    .psum_in(psum_vert[r][c]),
                    .a_out  (a_horz[r][c+1]),
                    .psum_out(psum_vert[r+1][c])
                );
            end
        end
        for (c = 0; c < PE_COLS; c = c + 1) begin : g_psum_out
            assign psum_bus[(c+1)*ACC_BITS-1 -: ACC_BITS] = psum_vert[PE_ROWS][c];
        end
    endgenerate

endmodule

`default_nettype wire
