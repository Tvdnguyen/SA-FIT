// Functional test of range_check, all three kinds on four lanes.
//
// The expected flag is recomputed here in 64-bit integer arithmetic from the
// bounds the test loads, not from the module's expressions. Lane values mix
// uniform 32-bit words, small values, the bounds and their neighbours, and
// clean values with one bit flipped. Prints RANGE_CHECK_PASS or RANGE_CHECK_FAIL.
//   iverilog -g2005 -o t.vvp tb_range_check.v ../rtl/range_check.v && vvp -n t.vvp

`timescale 1ns/1ps
`default_nettype none

module tb_range_check;

    localparam integer N  = 4;
    localparam integer AB = 32;
    localparam integer CYCLES = 20000;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg en  = 1'b0;
    reg cfg_load = 1'b0;
    // B = 17: the clean range is [-2^16, 2^16 - 1].
    reg  [AB-1:0] mask = 32'h7FFF0000;
    reg  [AB-1:0] lo   = 32'hFFFF0000;
    reg  [AB-1:0] hi   = 32'h0000FFFF;
    reg  [N*2*AB-1:0] lanes;
    reg  [N*AB-1:0]   x = {N*AB{1'b0}};
    wire f0, f1, f2;

    range_check #(.LANES(N), .ACC_BITS(AB), .KIND(0)) k0 (.clk(clk), .rst(rst), .en(en),
        .cfg_load(cfg_load), .cfg_a(mask), .cfg_b(hi), .cfg_lane(lanes), .x_bus(x), .flag(f0));
    range_check #(.LANES(N), .ACC_BITS(AB), .KIND(1)) k1 (.clk(clk), .rst(rst), .en(en),
        .cfg_load(cfg_load), .cfg_a(lo), .cfg_b(hi), .cfg_lane(lanes), .x_bus(x), .flag(f1));
    range_check #(.LANES(N), .ACC_BITS(AB), .KIND(2)) k2 (.clk(clk), .rst(rst), .en(en),
        .cfg_load(cfg_load), .cfg_a(lo), .cfg_b(hi), .cfg_lane(lanes), .x_bus(x), .flag(f2));

    // Per-lane bounds for KIND 2, as 64-bit integers.
    reg signed [63:0] llo [0:N-1];
    reg signed [63:0] lhi [0:N-1];

    always #5 clk = ~clk;

    integer seed = 20261010;
    integer cyc, i, mism = 0, n_flag0 = 0, n_flag2 = 0, kind;
    reg signed [63:0] v;
    reg [AB-1:0] w;
    reg exp01, exp2, exp01_q, exp2_q, en_q;

    function [AB-1:0] pick_value(input integer which);
        reg [AB-1:0] r;
        begin
            r = $random(seed);
            case (which)
                0: pick_value = r;
                1: pick_value = {{16{r[16]}}, r[15:0]};
                2: pick_value = 32'h0000FFFF + (r[1:0] == 0 ? 0 : (r[0] ? 1 : -1));
                3: pick_value = 32'hFFFF0000 + (r[1:0] == 0 ? 0 : (r[0] ? 1 : -1));
                4: pick_value = {{20{r[11]}}, r[11:0]} ^ (32'h1 << (16 + (r[31:27] % 16)));
                5: pick_value = (r[0] ? 32'd100 : -32'd100) + (r[2:1] == 0 ? 0 : (r[3] ? 1 : -1));
                6: pick_value = (r[0] ? 32'h7FFFFFFF : 32'h80000000);
                default: pick_value = {{24{r[7]}}, r[7:0]};
            endcase
        end
    endfunction

    initial begin
        llo[0] = -100;          lhi[0] = 100;
        llo[1] = -65536;        lhi[1] = 65535;
        llo[2] = 0;             lhi[2] = 0;
        llo[3] = -64'sd2147483648; lhi[3] = 64'sd2147483647;
        for (i = 0; i < N; i = i + 1)
            lanes[i*2*AB +: 2*AB] = {lhi[i][AB-1:0], llo[i][AB-1:0]};
        exp01_q = 1'b0; exp2_q = 1'b0; en_q = 1'b0;
        repeat (2) @(negedge clk);
        rst = 1'b0;
        cfg_load = 1'b1;
        @(negedge clk);
        cfg_load = 1'b0;
        for (cyc = 0; cyc < CYCLES; cyc = cyc + 1) begin
            @(negedge clk);
            // The flag of the values applied one cycle ago is visible now.
            if (cyc > 0) begin
                if (f0 !== (en_q & exp01_q) || f1 !== (en_q & exp01_q) || f2 !== (en_q & exp2_q)) begin
                    if (mism < 10)
                        $display("MISMATCH cyc=%0d f0=%b f1=%b f2=%b exp01=%b exp2=%b en=%b",
                                 cyc, f0, f1, f2, exp01_q, exp2_q, en_q);
                    mism = mism + 1;
                end
                n_flag0 = n_flag0 + f0;
                n_flag2 = n_flag2 + f2;
            end
            en = ($random(seed) % 8) != 0;
            exp01 = 1'b0;
            exp2  = 1'b0;
            for (i = 0; i < N; i = i + 1) begin
                kind = ($random(seed) & 32'h7fffffff) % 8;
                w = pick_value(kind);
                x[i*AB +: AB] = w;
                v = $signed(w);
                if (v < -64'sd65536 || v > 64'sd65535) exp01 = 1'b1;
                if (v < llo[i] || v > lhi[i]) exp2 = 1'b1;
            end
            exp01_q = exp01; exp2_q = exp2; en_q = en;
        end
        if (mism == 0 && n_flag0 > 0 && n_flag0 < CYCLES && n_flag2 > 0)
            $display("RANGE_CHECK_PASS cycles=%0d flags_kind01=%0d flags_kind2=%0d",
                     CYCLES, n_flag0, n_flag2);
        else
            $display("RANGE_CHECK_FAIL mismatches=%0d flags_kind01=%0d flags_kind2=%0d",
                     mism, n_flag0, n_flag2);
        $finish;
    end

endmodule

`default_nettype wire
