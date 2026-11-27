// Output-stationary array with the checks of the layer redundancy schedule.
//
// The array is sa_os_p with no protected PE; the checks sit at its boundary and
// the controller turns them on per layer, as in sa_is_sched.
//
// RUNG2, the copy on an idle row. Under OS each row holds one output position,
// so a fully connected layer at batch size one occupies row 0. With dup set, the
// input lane of row 1 takes the lane of row 0 delayed by one cycle, and row 1
// receives the weights of row 0 one cycle later through the b registers of row
// 0, so every accumulator of row 1 equals the one of row 0 one cycle later. A
// register row delays the accumulators of row 0 by that cycle, and a comparator
// flags a mismatch on the cycles that chk_en marks. The clear resets row 1 one
// cycle before it has finished, which is why the controller adds one cycle per
// tile in this mode and holds chk_en low on the cycle after a clear.
//
// RUNG1, a second run of a layer. ref_bus carries the accumulators of the first
// run, read back from the output buffer; the accumulators of row r are compared
// with it on the cycles that cmp_en[r] marks.
//
// A mismatch of either check sets err, which stays set until err_clr.
`timescale 1ns/1ps
`default_nettype none

module sa_os_sched #(
    parameter integer PE_ROWS  = 4,
    parameter integer PE_COLS  = 4,
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter integer RUNG1    = 1,
    parameter integer RUNG2    = 1
) (
    input  wire                                          clk,
    input  wire                                          rst,
    input  wire                                          clear,
    input  wire signed [PE_ROWS*IN_BITS-1:0]             a_bus,
    input  wire signed [PE_COLS*IN_BITS-1:0]             b_bus,
    output wire signed [PE_ROWS*PE_COLS*ACC_BITS-1:0]    psum_bus,
    input  wire                                          dup,
    input  wire                                          chk_en,
    input  wire        [PE_ROWS*PE_COLS*ACC_BITS-1:0]    ref_bus,
    input  wire        [PE_ROWS-1:0]                     cmp_en,
    input  wire                                          err_clr,
    output wire                                          err
);

    localparam integer ROWW = PE_COLS * ACC_BITS;

    wire [PE_ROWS*IN_BITS-1:0] a_arr;
    wire                       mis1, mis2;

    genvar r;
    generate
        if (RUNG2 != 0) begin : g_lane2
            // Cleared with the array, so that row 1 restarts one cycle after row 0
            // from the same zero state.
            wire [IN_BITS-1:0] a0_d;
            hreg #(.W(IN_BITS)) u_a0 (.clk(clk), .d((rst || clear) ? {IN_BITS{1'b0}} : a_bus[IN_BITS-1:0]), .q(a0_d));
            for (r = 0; r < PE_ROWS; r = r + 1) begin : g_lane
                if (r == 1) begin : g_mux
                    assign a_arr[(r+1)*IN_BITS-1 -: IN_BITS] = dup ? a0_d : a_bus[(r+1)*IN_BITS-1 -: IN_BITS];
                end else begin : g_pass
                    assign a_arr[(r+1)*IN_BITS-1 -: IN_BITS] = a_bus[(r+1)*IN_BITS-1 -: IN_BITS];
                end
            end
        end else begin : g_lane1
            assign a_arr = a_bus;
        end
    endgenerate

    wire arr_err;
    sa_os_p #(
        .PE_ROWS (PE_ROWS),
        .PE_COLS (PE_COLS),
        .IN_BITS (IN_BITS),
        .ACC_BITS(ACC_BITS),
        .KIND    (0)
    ) u_arr (
        .clk     (clk),
        .rst     (rst),
        .clear   (clear),
        .a_bus   (a_arr),
        .b_bus   (b_bus),
        .psum_bus(psum_bus),
        .rc_load (1'b0),
        .rc_min  ({ACC_BITS{1'b0}}),
        .rc_max  ({ACC_BITS{1'b0}}),
        .err     (arr_err)
    );

    generate
        if (RUNG2 != 0) begin : g_rung2
            wire [ROWW-1:0] row0_d;
            hreg #(.W(ROWW)) u_d0 (.clk(clk), .d(psum_bus[ROWW-1:0]), .q(row0_d));
            assign mis2 = dup && chk_en && (psum_bus[2*ROWW-1 -: ROWW] != row0_d);
        end else begin : g_no2
            assign mis2 = 1'b0;
        end
        if (RUNG1 != 0) begin : g_rung1
            wire [PE_ROWS-1:0] row_mis;
            for (r = 0; r < PE_ROWS; r = r + 1) begin : g_cmp
                assign row_mis[r] = cmp_en[r] &&
                    (psum_bus[(r+1)*ROWW-1 -: ROWW] != ref_bus[(r+1)*ROWW-1 -: ROWW]);
            end
            assign mis1 = |row_mis;
        end else begin : g_no1
            assign mis1 = 1'b0;
        end
    endgenerate

    reg err_q = 1'b0;
    always @(posedge clk) err_q <= err_clr ? 1'b0 : (err_q | mis1 | mis2);
    assign err = err_q;

endmodule

`default_nettype wire
