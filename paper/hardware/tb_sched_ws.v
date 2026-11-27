// Functional check of the schedule check on the weight-stationary array.
//
// Compile with -D ROWS=<r> -D COLS=<c>. The plain array u_ref and the array with
// rung 1 u_s see the same random stimulus, a weight load every 16 cycles.
//   1. Checks off: the two arrays agree bit for bit and err stays low.
//   2. Rung 1: every column of u_s is compared with u_ref, which stands for the
//      stored output of the first run. err stays low without an upset, and a
//      flipped accumulator bit and a flipped weight bit in u_s each raise it.
// Each upset lasts one cycle; err_clr clears the flag 16 cycles later, after the
// next weight load has removed the corruption.

`timescale 1ns/1ps
`default_nettype none

module tb_sched_ws;

    localparam integer R  = `ROWS;
    localparam integer C  = `COLS;
    localparam integer IB = 8;
    localparam integer AB = 32;
    localparam integer WW = R*C*IB, WA = R*IB, WO = C*AB;
    localparam integer BIT = 20;
    localparam integer P2 = 200, END = 520;
    localparam integer F_P = 292, F_W = 404, HOLD = 16;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg ld  = 1'b0;
    reg [C-1:0] cmp_en = {C{1'b0}};
    reg err_clr = 1'b0;
    integer seed = 20261028;

    reg  [WW-1:0] wbus = {WW{1'b0}};
    reg  [WA-1:0] abus = {WA{1'b0}};
    wire [WO-1:0] o_ref, o_s;
    wire e_ref, e_s;

    sa_ws_p #(.PE_ROWS(R), .PE_COLS(C), .KIND(0)) u_ref (.clk(clk), .rst(rst),
        .w_load(ld), .w_bus(wbus), .a_bus(abus), .psum_bus(o_ref), .rc_load(1'b0),
        .rc_min(32'sd0), .rc_max(32'sd0), .err(e_ref));
    sa_ws_sched #(.PE_ROWS(R), .PE_COLS(C)) u_s (.clk(clk), .rst(rst),
        .w_load(ld), .w_bus(wbus), .a_bus(abus), .psum_bus(o_s), .ref_bus(o_ref),
        .cmp_en(cmp_en), .err_clr(err_clr), .err(e_s));

    always #5 clk = ~clk;

    integer cyc = 0, k, which = -1;
    reg pend = 1'b0;
    reg [1:0] seen = 2'b0;
    integer bad = 0, false_err = 0;

    initial begin
        #200;
        forever begin
            @(negedge clk);
            rst = (cyc < 2);
            ld  = (cyc % 16 == 2);
            cmp_en = (cyc >= P2) ? {C{1'b1}} : {C{1'b0}};
            if (ld) for (k = 0; k < (WW + 31) / 32; k = k + 1) wbus[k*32 +: 32] = $random(seed);
            for (k = 0; k < (WA + 31) / 32; k = k + 1) abus[k*32 +: 32] = $random(seed);
            err_clr = 1'b0;
            if (cyc == F_P) begin
                which = 0; pend = 1'b1;
                u_s.u_arr.g_row[R-1].g_col[1].pe_inst.g_h.u_p.g_bit[BIT].g_one.r =
                    ~u_s.u_arr.g_row[R-1].g_col[1].pe_inst.g_h.u_p.g_bit[BIT].g_one.r;
            end
            if (cyc == F_W) begin
                which = 1; pend = 1'b1;
                u_s.u_arr.g_row[0].g_col[1].pe_inst.g_h.u_w.g_bit[5].g_one.r =
                    ~u_s.u_arr.g_row[0].g_col[1].pe_inst.g_h.u_w.g_bit[5].g_one.r;
            end
            if (cyc == F_P + HOLD || cyc == F_W + HOLD) begin
                err_clr = 1'b1; pend = 1'b0;
            end
            cyc = cyc + 1;
        end
    end

    always @(posedge clk) if (cyc > 3) begin
        #1;
        if (!pend && o_s !== o_ref && !err_clr) begin
            bad = bad + 1;
            if (bad < 4) $display("outputs differ at %0d without an upset", cyc);
        end
        if (e_s !== 1'b0) begin
            if (pend) seen[which] = 1'b1;
            else if (!err_clr) begin
                false_err = false_err + 1;
                if (false_err < 4) $display("err without an upset at %0d", cyc);
            end
        end
        if (cyc == END) begin
            if (bad == 0 && false_err == 0 && seen == 2'b11)
                $display("SCHED_PASS: WS %0dx%0d, %0d cycles, rung 1 flagged both upsets, no false flag",
                         R, C, cyc);
            else
                $display("SCHED_FAIL: WS %0dx%0d bad=%0d false_err=%0d seen=%b",
                         R, C, bad, false_err, seen);
            $finish;
        end
    end

endmodule

`default_nettype wire
