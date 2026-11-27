// Output-Stationary array with single-event multi-register injection.
//
// Drop-in replacement for sa_os_faulty.v: same module name and ports, so the
// existing testbench and compile path are reused, and exactly one of the two
// files is compiled into any one simulation (the module name is the seam, as
// with pe_mul). inject_pe_r, inject_pe_c and inject_register are ignored.
//
// The event is described per PE by six files in the simulation's working
// directory, one line per PE in row-major order (index r*PE_COLS + c), hex:
//   mf_m0.mem   XOR mask of a_reg      (IN_BITS)
//   mf_m1.mem   XOR mask of b_reg      (IN_BITS)
//   mf_m2.mem   XOR mask of psum_reg   (ACC_BITS)
//   mf_sen.mem  wire replacement enable, bit 0 = a_in, bit 1 = b_in (2 bits)
//   mf_s0.mem   value carried by a_in during the event (IN_BITS)
//   mf_s1.mem   value carried by b_in during the event (IN_BITS)
// Every PE applies its own entry at the single cycle inject_cycle when
// inject_enable is set. A missing file leaves its entries at zero.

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

    localparam integer NPE = PE_ROWS * PE_COLS;

    reg [IN_BITS-1:0]  mf_m0  [0:NPE-1];
    reg [IN_BITS-1:0]  mf_m1  [0:NPE-1];
    reg [ACC_BITS-1:0] mf_m2  [0:NPE-1];
    reg [1:0]          mf_sen [0:NPE-1];
    reg [IN_BITS-1:0]  mf_s0  [0:NPE-1];
    reg [IN_BITS-1:0]  mf_s1  [0:NPE-1];

    integer i;
    initial begin
        for (i = 0; i < NPE; i = i + 1) begin
            mf_m0[i] = 0; mf_m1[i] = 0; mf_m2[i] = 0;
            mf_sen[i] = 0; mf_s0[i] = 0; mf_s1[i] = 0;
        end
        $readmemh("mf_m0.mem",  mf_m0);
        $readmemh("mf_m1.mem",  mf_m1);
        $readmemh("mf_m2.mem",  mf_m2);
        $readmemh("mf_sen.mem", mf_sen);
        $readmemh("mf_s0.mem",  mf_s0);
        $readmemh("mf_s1.mem",  mf_s1);
    end

    wire inj = inject_enable && (cycle_idx == inject_cycle);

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
                wire [IN_BITS-1:0]  e_m0  = mf_m0 [r*PE_COLS + c];
                wire [IN_BITS-1:0]  e_m1  = mf_m1 [r*PE_COLS + c];
                wire [ACC_BITS-1:0] e_m2  = mf_m2 [r*PE_COLS + c];
                wire [1:0]          e_sen = mf_sen[r*PE_COLS + c];
                wire [IN_BITS-1:0]  e_s0  = mf_s0 [r*PE_COLS + c];
                wire [IN_BITS-1:0]  e_s1  = mf_s1 [r*PE_COLS + c];
                pe_os_mfault #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) pe_inst (
                    .clk(clk),
                    .rst(rst),
                    .clear(clear),
                    .a_in (a_horz[r][c]),
                    .b_in (b_vert[r][c]),
                    .a_out(a_horz[r][c+1]),
                    .b_out(b_vert[r+1][c]),
                    .psum_out(psum_pe[r][c]),
                    .inj(inj), .m0(e_m0), .m1(e_m1), .m2(e_m2),
                    .s_en(e_sen), .s0($signed(e_s0)), .s1($signed(e_s1))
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
