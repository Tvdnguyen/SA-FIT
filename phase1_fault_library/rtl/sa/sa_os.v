// Output-Stationary systolic array, parameterized PE_ROWS x PE_COLS grid of pe_os.
//
// Dataflow convention (matches phase1/dataflows/output_stationary.py):
//   - Computes one output tile O[PE_ROWS, PE_COLS] = A[PE_ROWS, K_TILE] * B[K_TILE, PE_COLS]
//     where K_TILE is the streamed contraction length. The tile constraint pins
//     M = PE_ROWS and N = PE_COLS; K may be chunked externally and accumulated
//     across passes by the Python plugin.
//   - Activation A streams LEFT -> RIGHT along rows with row-skew:
//     A[r, k] enters PE[r][0] at cycle k + r.
//   - Weight B streams TOP -> DOWN along columns with column-skew:
//     B[k, c] enters PE[0][c] at cycle k + c.
//   - A[r,k] and B[k,c] meet at PE[r][c] at cycle k + r + c -- the MAC.
//   - Partial sums accumulate IN PLACE inside each PE; psum_bus is a parallel
//     readout of all PE_ROWS*PE_COLS local accumulators (no drain network).
//
// Bit-bus packing:
//   - a_bus       : [PE_ROWS*IN_BITS - 1 : 0],          index r
//   - b_bus       : [PE_COLS*IN_BITS - 1 : 0],          index c
//   - psum_bus    : [PE_ROWS*PE_COLS*ACC_BITS - 1 : 0], index (r*PE_COLS + c)

`timescale 1ns/1ps
`default_nettype none

module sa_os #(
    parameter integer PE_ROWS  = 4,
    parameter integer PE_COLS  = 4,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          clear,
    input  wire signed [PE_ROWS*IN_BITS-1:0]             a_bus,
    input  wire signed [PE_COLS*IN_BITS-1:0]             b_bus,
    output wire signed [PE_ROWS*PE_COLS*ACC_BITS-1:0]    psum_bus
);

    // a_horz[r][c] enters PE[r][c] from the left:
    //   c = 0       -> external a_bus[r]
    //   c >= 1      -> PE[r][c-1].a_out
    // b_vert[r][c] enters PE[r][c] from above:
    //   r = 0       -> external b_bus[c]
    //   r >= 1      -> PE[r-1][c].b_out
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
                pe_os #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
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
