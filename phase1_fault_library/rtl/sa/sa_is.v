// Input-Stationary systolic array, parameterized PE_ROWS x PE_COLS grid of pe_is.
//
// Dataflow convention (matches phase1/dataflows/input_stationary.py):
//   - Computes one output tile O[PE_ROWS, N_TILE] = A[PE_ROWS, K] * B[K, N_TILE]
//     where K = PE_COLS (the contracted dimension is the array's column axis).
//   - Activation A preloaded into PEs: PE[r][c].in_reg = A[r][c]. Driven via
//     the flat `in_bus`, row-major: in_bus[r*PE_COLS + c] = A[r][c].
//   - Weight B streams TOP -> DOWN along columns: the external driver places
//     B[c, j] on w_bus[c] at cycle t such that t - c == j (column-skew).
//   - Partial sums stream LEFT -> RIGHT along rows; PE[r][PE_COLS-1] drains
//     O[r, j] onto psum_bus[r] when (cycle index = j + r + PE_COLS).
//
// Bit-bus packing (mirrors sa_ws.v):
//   - in_bus      : [PE_ROWS*PE_COLS*IN_BITS - 1 : 0],  index (r*PE_COLS + c)
//   - w_bus       : [PE_COLS*IN_BITS - 1 : 0],          index c
//   - psum_bus    : [PE_ROWS*ACC_BITS - 1 : 0],         index r

`timescale 1ns/1ps
`default_nettype none

module sa_is #(
    parameter integer PE_ROWS  = 4,
    parameter integer PE_COLS  = 4,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          in_load,
    input  wire signed [PE_ROWS*PE_COLS*IN_BITS-1:0]     in_bus,
    input  wire signed [PE_COLS*IN_BITS-1:0]             w_bus,
    output wire signed [PE_ROWS*ACC_BITS-1:0]            psum_bus
);

    // w_vert[r][c] enters PE[r][c] from above:
    //   r = 0       -> external w_bus[c]
    //   r >= 1      -> PE[r-1][c].w_out
    // psum_horz[r][c] enters PE[r][c] from the left:
    //   c = 0       -> 0 (no upstream PE)
    //   c >= 1      -> PE[r][c-1].psum_out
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
                pe_is #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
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
