// Systolic arrays for the FPGA replay of single-bit upsets.
//
// Each array instantiates the PEs of phase1_fault_library/rtl/pe/pe_<df>_mfault.v,
// whose single-mask behaviour is gated against the fault-injection RTL
// (Gate 14), so the board runs the same flip-flops and the same register
// semantics as the simulations that built the library. The event registers
// select one PE, one register and one bit at one cycle_idx: only that PE sees
// inj high, every other PE behaves as the fault-free PE. The wire-replacement
// inputs of the PEs are tied off, since the replay covers upsets of stored
// bits only.
//
// inj_reg follows the library order: 0 input, 1 weight, 2 accumulator. A bit
// index at or above the register width shifts the one-hot mask out to zero.

`timescale 1ns/1ps
`default_nettype none

module fv_masks #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire [1:0]          inj_reg,
    input  wire [4:0]          inj_bit,
    output wire [IN_BITS-1:0]  m0,
    output wire [IN_BITS-1:0]  m1,
    output wire [ACC_BITS-1:0] m2
);
    wire [IN_BITS-1:0]  op_bit  = {{(IN_BITS-1){1'b0}}, 1'b1} << inj_bit;
    wire [ACC_BITS-1:0] acc_bit = {{(ACC_BITS-1){1'b0}}, 1'b1} << inj_bit;
    assign m0 = (inj_reg == 2'd0) ? op_bit  : {IN_BITS{1'b0}};
    assign m1 = (inj_reg == 2'd1) ? op_bit  : {IN_BITS{1'b0}};
    assign m2 = (inj_reg == 2'd2) ? acc_bit : {ACC_BITS{1'b0}};
endmodule


module fv_sa_ws #(
    parameter integer PE_ROWS  = 8,
    parameter integer PE_COLS  = 8,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          w_load,
    input  wire signed [PE_ROWS*PE_COLS*IN_BITS-1:0]     w_bus,
    input  wire signed [PE_ROWS*IN_BITS-1:0]             a_bus,
    output wire signed [PE_COLS*ACC_BITS-1:0]            psum_bus,
    input  wire                                          hit,
    input  wire        [7:0]                             inj_r,
    input  wire        [7:0]                             inj_c,
    input  wire        [1:0]                             inj_reg,
    input  wire        [4:0]                             inj_bit
);
    wire [IN_BITS-1:0]  m0, m1;
    wire [ACC_BITS-1:0] m2;
    fv_masks #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_masks (
        .inj_reg(inj_reg), .inj_bit(inj_bit), .m0(m0), .m1(m1), .m2(m2));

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
                wire sel = hit && (inj_r == r) && (inj_c == c);
                pe_ws_mfault #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
                    .clk(clk),
                    .rst(rst),
                    .w_load(w_load),
                    .w_in   ($signed(w_bus[(r*PE_COLS + c + 1)*IN_BITS-1 -: IN_BITS])),
                    .a_in   (a_horz[r][c]),
                    .psum_in(psum_vert[r][c]),
                    .a_out  (a_horz[r][c+1]),
                    .psum_out(psum_vert[r+1][c]),
                    .inj(sel), .m0(m0), .m1(m1), .m2(m2),
                    .s_en(2'b00), .s0({IN_BITS{1'b0}}), .s1({IN_BITS{1'b0}})
                );
            end
        end
        for (c = 0; c < PE_COLS; c = c + 1) begin : g_psum_out
            assign psum_bus[(c+1)*ACC_BITS-1 -: ACC_BITS] = psum_vert[PE_ROWS][c];
        end
    endgenerate
endmodule


module fv_sa_is #(
    parameter integer PE_ROWS  = 8,
    parameter integer PE_COLS  = 8,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          in_load,
    input  wire signed [PE_ROWS*PE_COLS*IN_BITS-1:0]     in_bus,
    input  wire signed [PE_COLS*IN_BITS-1:0]             w_bus,
    output wire signed [PE_ROWS*ACC_BITS-1:0]            psum_bus,
    input  wire                                          hit,
    input  wire        [7:0]                             inj_r,
    input  wire        [7:0]                             inj_c,
    input  wire        [1:0]                             inj_reg,
    input  wire        [4:0]                             inj_bit
);
    wire [IN_BITS-1:0]  m0, m1;
    wire [ACC_BITS-1:0] m2;
    fv_masks #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_masks (
        .inj_reg(inj_reg), .inj_bit(inj_bit), .m0(m0), .m1(m1), .m2(m2));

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
                wire sel = hit && (inj_r == r) && (inj_c == c);
                pe_is_mfault #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
                    .clk(clk),
                    .rst(rst),
                    .in_load(in_load),
                    .in_data ($signed(in_bus[(r*PE_COLS + c + 1)*IN_BITS-1 -: IN_BITS])),
                    .w_in    (w_vert[r][c]),
                    .psum_in (psum_horz[r][c]),
                    .w_out   (w_vert[r+1][c]),
                    .psum_out(psum_horz[r][c+1]),
                    .inj(sel), .m0(m0), .m1(m1), .m2(m2),
                    .s_en(2'b00), .s0({IN_BITS{1'b0}}), .s1({IN_BITS{1'b0}})
                );
            end
        end
        for (r = 0; r < PE_ROWS; r = r + 1) begin : g_psum_out
            assign psum_bus[(r+1)*ACC_BITS-1 -: ACC_BITS] = psum_horz[r][PE_COLS];
        end
    endgenerate
endmodule


module fv_sa_os #(
    parameter integer PE_ROWS  = 8,
    parameter integer PE_COLS  = 8,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          clear,
    input  wire signed [PE_ROWS*IN_BITS-1:0]             a_bus,
    input  wire signed [PE_COLS*IN_BITS-1:0]             b_bus,
    output wire signed [PE_ROWS*PE_COLS*ACC_BITS-1:0]    psum_bus,
    input  wire                                          hit,
    input  wire        [7:0]                             inj_r,
    input  wire        [7:0]                             inj_c,
    input  wire        [1:0]                             inj_reg,
    input  wire        [4:0]                             inj_bit
);
    wire [IN_BITS-1:0]  m0, m1;
    wire [ACC_BITS-1:0] m2;
    fv_masks #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_masks (
        .inj_reg(inj_reg), .inj_bit(inj_bit), .m0(m0), .m1(m1), .m2(m2));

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
                wire sel = hit && (inj_r == r) && (inj_c == c);
                pe_os_mfault #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
                    .clk(clk),
                    .rst(rst),
                    .clear(clear),
                    .a_in (a_horz[r][c]),
                    .b_in (b_vert[r][c]),
                    .a_out(a_horz[r][c+1]),
                    .b_out(b_vert[r+1][c]),
                    .psum_out(psum_pe[r][c]),
                    .inj(sel), .m0(m0), .m1(m1), .m2(m2),
                    .s_en(2'b00), .s0({IN_BITS{1'b0}}), .s1({IN_BITS{1'b0}})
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
