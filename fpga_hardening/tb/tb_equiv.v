// Equivalence of one hardened array variant with the golden array.
//
// Compile with exactly one of -DDF_WS, -DDF_IS, -DDF_OS, plus
// -DHW_TOP=<variant module> -DROWS=<r> -DCOLS=<c>. Both arrays receive the same
// random stimulus every cycle, random load or clear pulses included, and their
// outputs are compared twice per cycle, after the inputs change and after the
// clock edge.
//
// -DUPSET_TMR=<path to one copy of a hardened bit> flips that copy at four
// cycles; the vote must hide every flip, so the run still ends EQUIV_PASS.
// -DNEG_CONTROL with -DUPSET_ONE=<path to an unhardened bit on the output
// bus> flips that bit once; the comparison must see it, ending NEG_DETECTED.

`timescale 1ns/1ps
`default_nettype none

module tb_equiv;

    localparam integer R    = `ROWS;
    localparam integer C    = `COLS;
    localparam integer IB   = 8;
    localparam integer AB   = 32;
    localparam integer NCYC = 4000;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg ld  = 1'b0;
    integer seed = 20261008;

`ifdef DF_WS
    localparam integer W1 = R*C*IB, W2 = R*IB, WO = C*AB;
    reg  [W1-1:0] bus1;
    reg  [W2-1:0] bus2;
    wire [WO-1:0] out_g, out_h;
    sa_ws #(.PE_ROWS(R), .PE_COLS(C)) g (.clk(clk), .rst(rst), .w_load(ld),
        .w_bus(bus1), .a_bus(bus2), .psum_bus(out_g));
    `HW_TOP h (.clk(clk), .rst(rst), .w_load(ld),
        .w_bus(bus1), .a_bus(bus2), .psum_bus(out_h));
`elsif DF_IS
    localparam integer W1 = R*C*IB, W2 = C*IB, WO = R*AB;
    reg  [W1-1:0] bus1;
    reg  [W2-1:0] bus2;
    wire [WO-1:0] out_g, out_h;
    sa_is #(.PE_ROWS(R), .PE_COLS(C)) g (.clk(clk), .rst(rst), .in_load(ld),
        .in_bus(bus1), .w_bus(bus2), .psum_bus(out_g));
    `HW_TOP h (.clk(clk), .rst(rst), .in_load(ld),
        .in_bus(bus1), .w_bus(bus2), .psum_bus(out_h));
`elsif DF_OS
    localparam integer W1 = R*IB, W2 = C*IB, WO = R*C*AB;
    reg  [W1-1:0] bus1;
    reg  [W2-1:0] bus2;
    wire [WO-1:0] out_g, out_h;
    sa_os #(.PE_ROWS(R), .PE_COLS(C)) g (.clk(clk), .rst(rst), .clear(ld),
        .a_bus(bus1), .b_bus(bus2), .psum_bus(out_g));
    `HW_TOP h (.clk(clk), .rst(rst), .clear(ld),
        .a_bus(bus1), .b_bus(bus2), .psum_bus(out_h));
`endif

    always #5 clk = ~clk;

    integer cyc, k, errs, first;

    task check;
        begin
            if (out_g !== out_h) begin
                errs = errs + 1;
                if (first < 0) first = cyc;
            end
        end
    endtask

    initial begin
        errs  = 0;
        first = -1;
        for (cyc = 0; cyc < NCYC; cyc = cyc + 1) begin
            @(negedge clk);
            rst = (cyc < 2);
            ld  = (($random(seed) & 15) == 0);
            for (k = 0; k < W1 / 32; k = k + 1) bus1[k*32 +: 32] = $random(seed);
            for (k = 0; k < W2 / 32; k = k + 1) bus2[k*32 +: 32] = $random(seed);
`ifdef UPSET_TMR
            if (cyc == 700 || cyc == 1301 || cyc == 2203 || cyc == 3107)
                `UPSET_TMR = ~`UPSET_TMR;
`endif
`ifdef NEG_CONTROL
            if (cyc == 1500) `UPSET_ONE = ~`UPSET_ONE;
`endif
            #1 check;
            @(posedge clk);
            #1 check;
        end
`ifdef NEG_CONTROL
        if (errs > 0) $display("NEG_DETECTED first=%0d mismatches=%0d", first, errs);
        else          $display("NEG_MISSED");
`else
        if (errs == 0) $display("EQUIV_PASS cycles=%0d", NCYC);
        else           $display("EQUIV_FAIL first=%0d mismatches=%0d", first, errs);
`endif
        $finish;
    end

endmodule

`default_nettype wire
