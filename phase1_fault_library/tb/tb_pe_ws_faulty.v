// Gate 9 testbench for the WS faulty PE.
//
// Drives the exact same hand-picked sequence as tb_pe_ws.v (Gate 1) so that
// with `+INJECT_EN=0` the printed STEP sequence is bit-identical to Gate 1
// (regression of golden behavior). With `+INJECT_EN=1` the testbench drives
// the fault-injection inputs to the PE so it XOR-flips the chosen register's
// MSB at the chosen cycle.
//
// Plusargs (all optional; defaults give golden behavior):
//   +INJECT_EN=0|1         (default 0)
//   +INJECT_CYCLE=<N>      (default 0)
//   +INJECT_REG=0|1|2      (0=INPUT, 1=WEIGHT, 2=PSUM)  (default 0)
//   +INJECT_PE_R=<N>       (default 0)
//   +INJECT_PE_C=<N>       (default 0)

`timescale 1ns/1ps

module tb_pe_ws_faulty;

    localparam integer IN_BITS  = 8;
    localparam integer ACC_BITS = 32;

    reg                            clk;
    reg                            rst;
    reg                            w_load;
    reg  signed [IN_BITS-1:0]      w_in;
    reg  signed [IN_BITS-1:0]      a_in;
    reg  signed [ACC_BITS-1:0]     psum_in;
    wire signed [IN_BITS-1:0]      a_out;
    wire signed [ACC_BITS-1:0]     psum_out;

    reg  [31:0] cycle_idx;
    reg         inject_enable;
    reg  [31:0] inject_cycle;
    reg  [15:0] inject_pe_r;
    reg  [15:0] inject_pe_c;
    reg  [1:0]  inject_register;

    integer step;
    integer tmp;

    pe_ws_faulty #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS),
                   .PE_R(0), .PE_C(0)) dut (
        .clk(clk), .rst(rst),
        .w_load(w_load), .w_in(w_in),
        .a_in(a_in), .psum_in(psum_in),
        .a_out(a_out), .psum_out(psum_out),
        .cycle_idx(cycle_idx),
        .inject_enable(inject_enable),
        .inject_cycle(inject_cycle),
        .inject_pe_r(inject_pe_r),
        .inject_pe_c(inject_pe_c),
        .inject_register(inject_register)
    );

    always #5 clk = ~clk;

    task drive_and_check;
        input        next_w_load;
        input signed [IN_BITS-1:0]  next_w_in;
        input signed [IN_BITS-1:0]  next_a_in;
        input signed [ACC_BITS-1:0] next_psum_in;
        begin
            cycle_idx = step + 1;   // PE sees this value during the next posedge
            w_load    = next_w_load;
            w_in      = next_w_in;
            a_in      = next_a_in;
            psum_in   = next_psum_in;
            @(posedge clk); #1;
            step = step + 1;
            $display("STEP %0d a_out=%0d psum_out=%0d",
                     step, $signed(a_out), $signed(psum_out));
            // SEU-INJ-SPEC-2.1 V1/V2: the discriminating observable is the
            // STORED state, not the output sequence -- both SEU and SET
            // corrupt the output at the strike step. Read the regs back
            // hierarchically so a test can assert persistence (held classes)
            // versus restoration (streaming classes) at step tau+1.
            $display("REGS %0d w_reg=%0d a_reg=%0d psum_reg=%0d",
                     step, $signed(dut.w_reg), $signed(dut.a_reg),
                     $signed(dut.psum_reg));
        end
    endtask

    initial begin
        clk     = 1'b0;
        rst     = 1'b1;
        w_load  = 1'b0;
        w_in    = '0;
        a_in    = '0;
        psum_in = '0;
        step    = 0;
        cycle_idx = '0;

        // Defaults: golden behavior.
        inject_enable   = 1'b0;
        inject_cycle    = 32'd0;
        inject_pe_r     = 16'd0;
        inject_pe_c     = 16'd0;
        inject_register = 2'd0;

        // Override from plusargs.
        if ($value$plusargs("INJECT_EN=%d",    tmp)) inject_enable   = tmp[0];
        if ($value$plusargs("INJECT_CYCLE=%d", tmp)) inject_cycle    = tmp;
        if ($value$plusargs("INJECT_PE_R=%d",  tmp)) inject_pe_r     = tmp[15:0];
        if ($value$plusargs("INJECT_PE_C=%d",  tmp)) inject_pe_c     = tmp[15:0];
        if ($value$plusargs("INJECT_REG=%d",   tmp)) inject_register = tmp[1:0];

        $display("FAULT_CFG en=%0d cycle=%0d reg=%0d pe=(%0d,%0d)",
                 inject_enable, inject_cycle, inject_register,
                 inject_pe_r, inject_pe_c);

        // Hold rst high across one posedge to clear regs deterministically.
        @(posedge clk); #1;
        rst = 1'b0;

        // Same sequence as Gate 1.
        drive_and_check(1'b1, 8'sd5,   8'sd0,   32'sd0);
        drive_and_check(1'b0, 8'sd0,   8'sd3,   32'sd0);
        drive_and_check(1'b0, 8'sd0,  -8'sd2,   32'sd10);
        drive_and_check(1'b0, 8'sd0,   8'sd7,   32'sd100);
        drive_and_check(1'b1, -8'sd3,  8'sd0,   32'sd0);
        drive_and_check(1'b0, 8'sd0,   8'sd10,  32'sd200);
        drive_and_check(1'b0, 8'sd0,  -8'sd1,  -32'sd50);
        drive_and_check(1'b0, 8'sd0,   8'sd127,-32'sd300);
        drive_and_check(1'b0, 8'sd0,  -8'sd128, 32'sd1000);

        $finish;
    end

endmodule
