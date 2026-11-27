// Switching activity for the power estimate of one implemented variant.
//
// Drives the post-route functional netlist of a variant (module `HW_TOP) with
// the same workload for every variant: uniform random INT8 operands every
// cycle, and a load (WS, IS) or clear (OS) every 16 cycles. Compile with one
// of -d DF_WS / DF_IS / DF_OS and -d ROWS=<r> -d COLS=<c>; tcl/saif.tcl runs
// it for a fixed time and records the activity of every net under dut.

`timescale 1ns/1ps
`default_nettype none

module tb_power;

    localparam integer R  = `ROWS;
    localparam integer C  = `COLS;
    localparam integer IB = 8;
    localparam integer AB = 32;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg ld  = 1'b0;
    integer seed = 20261008;

`ifdef DF_WS
    localparam integer W1 = R*C*IB, W2 = R*IB, WO = C*AB;
`elsif DF_IS
    localparam integer W1 = R*C*IB, W2 = C*IB, WO = R*AB;
`else
    localparam integer W1 = R*IB, W2 = C*IB, WO = R*C*AB;
`endif
    reg  [W1-1:0] bus1 = {W1{1'b0}};
    reg  [W2-1:0] bus2 = {W2{1'b0}};
    wire [WO-1:0] out;

`ifdef PROT
    // A variant with protected PEs: the ICECS range of a layer, loaded once after
    // reset as a layer would load it, and the DMR error flag left open.
    reg  rc_load = 1'b0;
    wire [AB-1:0] rc_min = -32'sd262144, rc_max = 32'sd262144;
    wire err;
    `define CHK_PORTS , .rc_load(rc_load), .rc_min(rc_min), .rc_max(rc_max), .err(err)
`elsif CHK
    // A variant with a range check on its outputs: bounds for a 17-bit clean
    // range, loaded once after reset, as a layer would load them.
    localparam integer LN = `CHK_LANES;
    localparam [AB-1:0] MASK = 32'h7FFF0000, LO = 32'hFFFF0000, HI = 32'h0000FFFF;
    reg  cfg_load = 1'b0;
    wire [AB-1:0] cfg_a = (`CHK_KIND == 0) ? MASK : LO;
    wire [AB-1:0] cfg_b = HI;
    wire [LN*2*AB-1:0] cfg_lane = {LN{HI, LO}};
    wire flag;
    `define CHK_PORTS , .cfg_load(cfg_load), .cfg_a(cfg_a), .cfg_b(cfg_b), .cfg_lane(cfg_lane), .flag(flag)
`else
    `define CHK_PORTS
`endif

`ifdef DF_WS
    `HW_TOP dut (.clk(clk), .rst(rst), .w_load(ld), .w_bus(bus1), .a_bus(bus2), .psum_bus(out) `CHK_PORTS);
`elsif DF_IS
    `HW_TOP dut (.clk(clk), .rst(rst), .in_load(ld), .in_bus(bus1), .w_bus(bus2), .psum_bus(out) `CHK_PORTS);
`else
    `HW_TOP dut (.clk(clk), .rst(rst), .clear(ld), .a_bus(bus1), .b_bus(bus2), .psum_bus(out) `CHK_PORTS);
`endif

    always #5 clk = ~clk;

    integer cyc = 0, k;
    initial begin
        #200;
        forever begin
            @(negedge clk);
            rst = (cyc < 2);
`ifdef PROT
            rc_load = (cyc == 3);
`elsif CHK
            cfg_load = (cyc == 3);
`endif
            ld  = (cyc % 16 == 2);
            // The stationary operand changes only when it is loaded; the
            // streamed operands change every cycle.
`ifdef DF_OS
            for (k = 0; k < W1 / 32; k = k + 1) bus1[k*32 +: 32] = $random(seed);
`else
            if (ld) for (k = 0; k < W1 / 32; k = k + 1) bus1[k*32 +: 32] = $random(seed);
`endif
            for (k = 0; k < W2 / 32; k = k + 1) bus2[k*32 +: 32] = $random(seed);
            cyc = cyc + 1;
        end
    end

endmodule

`default_nettype wire
