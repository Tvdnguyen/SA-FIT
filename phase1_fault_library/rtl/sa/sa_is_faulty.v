// Input-Stationary systolic array with single-bit fault injection (Gate 11).
//
// Functionally identical to sa_is.v in golden mode. All PEs receive the
// same broadcast inject_* signals; each PE self-selects via its PE_R/PE_C
// compile-time parameters.
//
//   - register = 2'b00 (INPUT)   → in_reg's  MSB   (stationary)
//   - register = 2'b01 (WEIGHT)  → w_reg's   MSB   (streams down)
//   - register = 2'b10 (PSUM)    → psum_reg's MSB  (streams right)
//
// Cycle convention: cycle_idx=1 at in_load posedge; cycle_idx=k+2 at the
// k-th compute posedge.

`timescale 1ns/1ps
`default_nettype none

module sa_is_faulty #(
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
    output wire signed [PE_ROWS*ACC_BITS-1:0]            psum_bus,

    input  wire        [31:0]                            cycle_idx,
    input  wire                                          inject_enable,
    input  wire        [31:0]                            inject_cycle,
    input  wire        [15:0]                            inject_pe_r,
    input  wire        [15:0]                            inject_pe_c,
    input  wire        [1:0]                             inject_register
);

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
                pe_is_faulty #(
                    .IN_BITS(IN_BITS),
                    .ACC_BITS(ACC_BITS),
                    .PE_R(r),
                    .PE_C(c)
                ) pe_inst (
                    .clk(clk),
                    .rst(rst),
                    .in_load(in_load),
                    .in_data ($signed(in_bus[(r*PE_COLS + c + 1)*IN_BITS-1 -: IN_BITS])),
                    .w_in    (w_vert[r][c]),
                    .psum_in (psum_horz[r][c]),
                    .w_out   (w_vert[r+1][c]),
                    .psum_out(psum_horz[r][c+1]),
                    .cycle_idx(cycle_idx),
                    .inject_enable(inject_enable),
                    .inject_cycle(inject_cycle),
                    .inject_pe_r(inject_pe_r),
                    .inject_pe_c(inject_pe_c),
                    .inject_register(inject_register)
                );
            end
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_psum_out
            assign psum_bus[(r+1)*ACC_BITS-1 -: ACC_BITS] = psum_horz[r][PE_COLS];
        end
    endgenerate

endmodule

`default_nettype wire
