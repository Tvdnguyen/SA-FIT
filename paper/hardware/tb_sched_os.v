// Functional check of the schedule checks on the output-stationary array.
//
// Compile with -D ROWS=<r> -D COLS=<c>, r >= 2. The plain array u_ref and the
// array with both rungs u_s see the same random stimulus, a clear every 16 cycles.
//   1. Checks off: the two arrays agree bit for bit and err stays low.
//   2. Rung 1: every row of u_s is compared with u_ref, which stands for the
//      stored output of the first run. err stays low without an upset, and an
//      accumulator bit flipped in u_s raises it.
//   3. Rung 2: row 1 is the copy of row 0, and chk_en is low on the cycle after
//      each clear. err stays low without an upset. A flipped b register of row 0
//      raises err while row 0 still agrees with u_ref, because only the copy
//      multiplies that register. A flipped accumulator bit in row 1, and one in
//      row 0, each raise err. Rows 2 and up are not compared in this mode.
// Each upset lasts one cycle, as an SEU does; the weight upset is injected six
// cycles after a clear, once the operand chains are full, the accumulator upsets
// two cycles after a clear; err_clr clears the flag 16 cycles later, after the
// next clear has removed the corruption.

`timescale 1ns/1ps
`default_nettype none

module tb_sched_os;

    localparam integer R  = `ROWS;
    localparam integer C  = `COLS;
    localparam integer IB = 8;
    localparam integer AB = 32;
    localparam integer WA = R*IB, WB = C*IB, WO = R*C*AB, ROWW = C*AB;
    localparam integer CW = C / 2;
    localparam integer BIT = 20;
    localparam integer P2 = 200, P3 = 400, DUP = 402, END = 720;
    localparam integer F_R1 = 292, F_W = 520, F_A1 = 580, F_A0 = 644, HOLD = 16;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg clr = 1'b0;
    reg dup = 1'b0;
    reg chk_en = 1'b0;
    reg [R-1:0] cmp_en = {R{1'b0}};
    reg err_clr = 1'b0;
    integer seed = 20261028;

    reg  [WA-1:0] abus = {WA{1'b0}};
    reg  [WB-1:0] bbus = {WB{1'b0}};
    wire [WO-1:0] o_ref, o_s;
    wire e_ref, e_s;

    sa_os_p #(.PE_ROWS(R), .PE_COLS(C), .KIND(0)) u_ref (.clk(clk), .rst(rst),
        .clear(clr), .a_bus(abus), .b_bus(bbus), .psum_bus(o_ref), .rc_load(1'b0),
        .rc_min(32'sd0), .rc_max(32'sd0), .err(e_ref));
    sa_os_sched #(.PE_ROWS(R), .PE_COLS(C), .RUNG1(1), .RUNG2(1)) u_s (.clk(clk), .rst(rst),
        .clear(clr), .a_bus(abus), .b_bus(bbus), .psum_bus(o_s), .dup(dup),
        .chk_en(chk_en), .ref_bus(o_ref), .cmp_en(cmp_en), .err_clr(err_clr), .err(e_s));

    always #5 clk = ~clk;

    integer cyc = 0, k, which = -1;
    reg pend = 1'b0;
    reg [3:0] seen = 4'b0;
    integer bad = 0, false_err = 0, row0_bad = 0;

    initial begin
        #200;
        forever begin
            @(negedge clk);
            rst = (cyc < 2);
            clr = (cyc % 16 == 2);
            dup = (cyc >= DUP);
            chk_en = (cyc >= DUP + 2) && (cyc % 16 != 3);
            cmp_en = (cyc >= P2 && cyc < P3) ? {R{1'b1}} : {R{1'b0}};
            for (k = 0; k < (WA + 31) / 32; k = k + 1) abus[k*32 +: 32] = $random(seed);
            for (k = 0; k < (WB + 31) / 32; k = k + 1) bbus[k*32 +: 32] = $random(seed);
            err_clr = 1'b0;
            if (cyc == F_R1) begin
                which = 0; pend = 1'b1;
                u_s.u_arr.g_row[R-1].g_col[1].pe_inst.g_h.u_p.g_bit[BIT].g_one.r =
                    ~u_s.u_arr.g_row[R-1].g_col[1].pe_inst.g_h.u_p.g_bit[BIT].g_one.r;
            end
            if (cyc == F_W) begin
                which = 1; pend = 1'b1;
                u_s.u_arr.g_row[0].g_col[CW].pe_inst.g_h.u_b.g_bit[5].g_one.r =
                    ~u_s.u_arr.g_row[0].g_col[CW].pe_inst.g_h.u_b.g_bit[5].g_one.r;
            end
            if (cyc == F_A1) begin
                which = 2; pend = 1'b1;
                u_s.u_arr.g_row[1].g_col[1].pe_inst.g_h.u_p.g_bit[BIT].g_one.r =
                    ~u_s.u_arr.g_row[1].g_col[1].pe_inst.g_h.u_p.g_bit[BIT].g_one.r;
            end
            if (cyc == F_A0) begin
                which = 3; pend = 1'b1;
                u_s.u_arr.g_row[0].g_col[1].pe_inst.g_h.u_p.g_bit[BIT].g_one.r =
                    ~u_s.u_arr.g_row[0].g_col[1].pe_inst.g_h.u_p.g_bit[BIT].g_one.r;
            end
            if (cyc == F_R1 + HOLD || cyc == F_W + HOLD || cyc == F_A1 + HOLD || cyc == F_A0 + HOLD) begin
                err_clr = 1'b1; pend = 1'b0;
            end
            cyc = cyc + 1;
        end
    end

    always @(posedge clk) if (cyc > 3) begin
        #1;
        if (cyc <= P3 && !pend && o_s !== o_ref) begin
            bad = bad + 1;
            if (bad < 4) $display("outputs differ at %0d without an upset", cyc);
        end
        if (cyc > P3 && !(pend && which == 3) && o_s[ROWW-1:0] !== o_ref[ROWW-1:0]) begin
            row0_bad = row0_bad + 1;
            if (row0_bad < 4) $display("row 0 differs at %0d (upset %0d)", cyc, which);
        end
        if (e_s !== 1'b0) begin
            if (pend) seen[which] = 1'b1;
            else if (!err_clr) begin
                false_err = false_err + 1;
                if (false_err < 4) $display("err without an upset at %0d", cyc);
            end
        end
        if (cyc == END) begin
            if (bad == 0 && row0_bad == 0 && false_err == 0 && seen == 4'b1111)
                $display("SCHED_PASS: OS %0dx%0d, %0d cycles, rung 1 and rung 2 flagged all four upsets, no false flag",
                         R, C, cyc);
            else
                $display("SCHED_FAIL: OS %0dx%0d bad=%0d row0_bad=%0d false_err=%0d seen=%b",
                         R, C, bad, row0_bad, false_err, seen);
            $finish;
        end
    end

endmodule

`default_nettype wire
