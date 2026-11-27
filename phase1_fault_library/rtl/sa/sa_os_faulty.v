// Output-Stationary systolic array with single-bit fault injection (Gate 11).
//
// Functionally identical to sa_os.v in golden mode. All PEs receive the
// same broadcast inject_* signals; each PE self-selects via its PE_R/PE_C
// compile-time parameters.
//
//   - register = 2'b00 (INPUT)   → a_reg's MSB   (streams right)
//   - register = 2'b01 (WEIGHT)  → b_reg's MSB   (streams down)
//   - register = 2'b10 (PSUM)    → psum_reg's MSB (local accumulator)
//
// Cycle convention: cycle_idx=1 at the clear posedge; cycle_idx=k+2 at
// the k-th compute posedge.

`timescale 1ns/1ps
`default_nettype none

module sa_os_faulty #(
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
    output wire signed [PE_ROWS*PE_COLS*ACC_BITS-1:0]    psum_bus,

    input  wire        [31:0]                            cycle_idx,
    input  wire                                          inject_enable,
    input  wire        [31:0]                            inject_cycle,
    input  wire        [15:0]                            inject_pe_r,
    input  wire        [15:0]                            inject_pe_c,
    input  wire        [1:0]                             inject_register
);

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
                pe_os_faulty #(
                    .IN_BITS(IN_BITS),
                    .ACC_BITS(ACC_BITS),
                    .PE_R(r),
                    .PE_C(c)
                ) pe_inst (
                    .clk(clk),
                    .rst(rst),
                    .clear(clear),
                    .a_in (a_horz[r][c]),
                    .b_in (b_vert[r][c]),
                    .a_out(a_horz[r][c+1]),
                    .b_out(b_vert[r+1][c]),
                    .psum_out(psum_pe[r][c]),
                    .cycle_idx(cycle_idx),
                    .inject_enable(inject_enable),
                    .inject_cycle(inject_cycle),
                    .inject_pe_r(inject_pe_r),
                    .inject_pe_c(inject_pe_c),
                    .inject_register(inject_register)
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
