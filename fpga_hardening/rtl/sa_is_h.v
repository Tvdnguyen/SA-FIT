// Input-stationary array of pe_is_h, for synthesis.
//
// Ports and dataflow are those of phase1_fault_library/rtl/sa/sa_is.v. HMASK
// uses the 48-bit-per-PE layout described in sa_ws_h.v.

`timescale 1ns/1ps
`default_nettype none

module sa_is_h #(
    parameter integer PE_ROWS  = 4,
    parameter integer PE_COLS  = 4,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter [PE_ROWS*PE_COLS*(2*IN_BITS+ACC_BITS)-1:0] HMASK =
        {(PE_ROWS*PE_COLS*(2*IN_BITS+ACC_BITS)){1'b0}}
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          in_load,
    input  wire signed [PE_ROWS*PE_COLS*IN_BITS-1:0]     in_bus,
    input  wire signed [PE_COLS*IN_BITS-1:0]             w_bus,
    output wire signed [PE_ROWS*ACC_BITS-1:0]            psum_bus
);

    localparam integer HW = 2 * IN_BITS + ACC_BITS;

    wire signed [IN_BITS-1:0]  w_vert   [0:PE_ROWS][0:PE_COLS-1];
    wire signed [ACC_BITS-1:0] psum_horz[0:PE_ROWS-1][0:PE_COLS];

    genvar r, c;
    generate
        for (c = 0; c < PE_COLS; c = c + 1) begin : g_w_in
            assign w_vert[0][c] = $signed(w_bus[(c+1)*IN_BITS-1 -: IN_BITS]);
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_psum_in
            assign psum_horz[r][0] = {ACC_BITS{1'b0}};
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_row
            for (c = 0; c < PE_COLS; c = c + 1) begin : g_col
                pe_is_h #(
                    .IN_BITS (IN_BITS),
                    .ACC_BITS(ACC_BITS),
                    .H_IN    (HMASK[(r*PE_COLS + c)*HW             +: IN_BITS]),
                    .H_WT    (HMASK[(r*PE_COLS + c)*HW + IN_BITS   +: IN_BITS]),
                    .H_ACC   (HMASK[(r*PE_COLS + c)*HW + 2*IN_BITS +: ACC_BITS])
                ) pe_inst (
                    .clk(clk),
                    .rst(rst),
                    .in_load(in_load),
                    .in_data ($signed(in_bus[(r*PE_COLS + c + 1)*IN_BITS-1 -: IN_BITS])),
                    .w_in    (w_vert[r][c]),
                    .psum_in (psum_horz[r][c]),
                    .w_out   (w_vert[r+1][c]),
                    .psum_out(psum_horz[r][c+1])
                );
            end
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_psum_out
            assign psum_bus[(r+1)*ACC_BITS-1 -: ACC_BITS] = psum_horz[r][PE_COLS];
        end
    endgenerate

endmodule

`default_nettype wire
