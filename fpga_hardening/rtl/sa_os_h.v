// Output-stationary array of pe_os_h, for synthesis.
//
// Ports and dataflow are those of phase1_fault_library/rtl/sa/sa_os.v. HMASK
// uses the 48-bit-per-PE layout described in sa_ws_h.v.

`timescale 1ns/1ps
`default_nettype none

module sa_os_h #(
    parameter integer PE_ROWS  = 4,
    parameter integer PE_COLS  = 4,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter [PE_ROWS*PE_COLS*(2*IN_BITS+ACC_BITS)-1:0] HMASK =
        {(PE_ROWS*PE_COLS*(2*IN_BITS+ACC_BITS)){1'b0}}
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          clear,
    input  wire signed [PE_ROWS*IN_BITS-1:0]             a_bus,
    input  wire signed [PE_COLS*IN_BITS-1:0]             b_bus,
    output wire signed [PE_ROWS*PE_COLS*ACC_BITS-1:0]    psum_bus
);

    localparam integer HW = 2 * IN_BITS + ACC_BITS;

    wire signed [IN_BITS-1:0]  a_horz [0:PE_ROWS-1][0:PE_COLS];
    wire signed [IN_BITS-1:0]  b_vert [0:PE_ROWS][0:PE_COLS-1];
    wire signed [ACC_BITS-1:0] psum_pe[0:PE_ROWS-1][0:PE_COLS-1];

    genvar r, c;
    generate
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_a_in
            assign a_horz[r][0] = $signed(a_bus[(r+1)*IN_BITS-1 -: IN_BITS]);
        end
        for (c = 0; c < PE_COLS; c = c + 1) begin : g_b_in
            assign b_vert[0][c] = $signed(b_bus[(c+1)*IN_BITS-1 -: IN_BITS]);
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_row
            for (c = 0; c < PE_COLS; c = c + 1) begin : g_col
                pe_os_h #(
                    .IN_BITS (IN_BITS),
                    .ACC_BITS(ACC_BITS),
                    .H_IN    (HMASK[(r*PE_COLS + c)*HW             +: IN_BITS]),
                    .H_WT    (HMASK[(r*PE_COLS + c)*HW + IN_BITS   +: IN_BITS]),
                    .H_ACC   (HMASK[(r*PE_COLS + c)*HW + 2*IN_BITS +: ACC_BITS])
                ) pe_inst (
                    .clk(clk),
                    .rst(rst),
                    .clear(clear),
                    .a_in (a_horz[r][c]),
                    .b_in (b_vert[r][c]),
                    .a_out(a_horz[r][c+1]),
                    .b_out(b_vert[r+1][c]),
                    .psum_out(psum_pe[r][c])
                );
            end
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_psum_row
            for (c = 0; c < PE_COLS; c = c + 1) begin : g_psum_col
                assign psum_bus[(r*PE_COLS + c + 1)*ACC_BITS-1 -: ACC_BITS] = psum_pe[r][c];
            end
        end
    endgenerate

endmodule

`default_nettype wire
