// Weight-Stationary systolic array, parameterized PE_ROWS x PE_COLS grid of pe_ws.
//
// Dataflow convention (matches phase1/dataflows/ws.py):
//   - Computes one output tile O[M_TILE, PE_COLS] = A[M_TILE, K] * B[K, PE_COLS]
//     where the K dimension is contracted by the array; required K == PE_ROWS.
//   - Weights B preloaded into PEs: pe(r, c).w_reg = B[r, c]. Driven via the flat
//     `w_bus`, row-major: w_bus[r*PE_COLS + c] = B[r, c].
//   - A streams left -> right: at cycle t after the load posedge, the external
//     driver places A[m = t - r, k = r] on a_bus[r] when 0 <= t - r < M_TILE.
//   - Partial sums stream top -> bottom: psum_vert[0][c] = 0; PE[R-1][c] drains
//     O[m, c] onto psum_bus[c] when (cycle index = m + PE_ROWS - 1 + c).
//
// Bit-bus packing:
//   - w_bus       : [PE_ROWS*PE_COLS*IN_BITS - 1 : 0], index (r*PE_COLS + c)
//   - a_bus       : [PE_ROWS*IN_BITS - 1 : 0],        index r
//   - psum_bus    : [PE_COLS*ACC_BITS - 1 : 0],       index c

`timescale 1ns/1ps
`default_nettype none

module sa_ws #(
    parameter integer PE_ROWS  = 4,
    parameter integer PE_COLS  = 4,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          w_load,
    input  wire signed [PE_ROWS*PE_COLS*IN_BITS-1:0]     w_bus,
    input  wire signed [PE_ROWS*IN_BITS-1:0]             a_bus,
    output wire signed [PE_COLS*ACC_BITS-1:0]            psum_bus
);

    // a_horz[r][c] enters PE[r][c] from the left:
    //   c = 0       -> external a_bus[r]
    //   c >= 1      -> PE[r][c-1].a_out
    // psum_vert[r][c] enters PE[r][c] from above:
    //   r = 0       -> 0 (no upstream PE)
    //   r >= 1      -> PE[r-1][c].psum_out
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
                pe_ws #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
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
