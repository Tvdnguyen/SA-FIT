// Gate 9 testbench for the OS faulty PE. Mirrors tb_pe_os.v's sequence;
// plusargs accepted are identical to tb_pe_ws_faulty.v.

`timescale 1ns/1ps

module tb_pe_os_faulty;

    localparam integer IN_BITS  = 8;
    localparam integer ACC_BITS = 32;

    reg                            clk;
    reg                            rst;
    reg                            clear;
    reg  signed [IN_BITS-1:0]      a_in;
    reg  signed [IN_BITS-1:0]      b_in;
    wire signed [IN_BITS-1:0]      a_out;
    wire signed [IN_BITS-1:0]      b_out;
    wire signed [ACC_BITS-1:0]     psum_out;

    reg  [31:0] cycle_idx;
    reg         inject_enable;
    reg  [31:0] inject_cycle;
    reg  [15:0] inject_pe_r;
    reg  [15:0] inject_pe_c;
    reg  [1:0]  inject_register;

    integer step;
    integer tmp;

    pe_os_faulty #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS),
                   .PE_R(0), .PE_C(0)) dut (
        .clk(clk), .rst(rst), .clear(clear),
        .a_in(a_in), .b_in(b_in),
        .a_out(a_out), .b_out(b_out), .psum_out(psum_out),
        .cycle_idx(cycle_idx),
        .inject_enable(inject_enable),
        .inject_cycle(inject_cycle),
        .inject_pe_r(inject_pe_r),
        .inject_pe_c(inject_pe_c),
        .inject_register(inject_register)
    );

    always #5 clk = ~clk;

    task drive_and_check;
        input        next_clear;
        input signed [IN_BITS-1:0] next_a;
        input signed [IN_BITS-1:0] next_b;
        begin
            cycle_idx = step + 1;
            clear = next_clear;
            a_in  = next_a;
            b_in  = next_b;
            @(posedge clk); #1;
            step = step + 1;
            $display("STEP %0d a_out=%0d b_out=%0d psum_out=%0d",
                     step, $signed(a_out), $signed(b_out), $signed(psum_out));
            // SEU-INJ-SPEC-2.1 V1/V2 read-back — see tb_pe_ws_faulty.v.
            $display("REGS %0d a_reg=%0d b_reg=%0d psum_reg=%0d",
                     step, $signed(dut.a_reg), $signed(dut.b_reg),
                     $signed(dut.psum_reg));
        end
    endtask

    initial begin
        clk     = 1'b0;
        rst     = 1'b1;
        clear   = 1'b0;
        a_in    = '0;
        b_in    = '0;
        step    = 0;
        cycle_idx = '0;

        inject_enable   = 1'b0;
        inject_cycle    = 32'd0;
        inject_pe_r     = 16'd0;
        inject_pe_c     = 16'd0;
        inject_register = 2'd0;

        if ($value$plusargs("INJECT_EN=%d",    tmp)) inject_enable   = tmp[0];
        if ($value$plusargs("INJECT_CYCLE=%d", tmp)) inject_cycle    = tmp;
        if ($value$plusargs("INJECT_PE_R=%d",  tmp)) inject_pe_r     = tmp[15:0];
        if ($value$plusargs("INJECT_PE_C=%d",  tmp)) inject_pe_c     = tmp[15:0];
        if ($value$plusargs("INJECT_REG=%d",   tmp)) inject_register = tmp[1:0];

        $display("FAULT_CFG en=%0d cycle=%0d reg=%0d pe=(%0d,%0d)",
                 inject_enable, inject_cycle, inject_register,
                 inject_pe_r, inject_pe_c);

        @(posedge clk); #1;
        rst = 1'b0;

        drive_and_check(1'b1, 8'sd0,    8'sd0);
        drive_and_check(1'b0, 8'sd3,    8'sd2);
        drive_and_check(1'b0, 8'sd5,    8'sd4);
        drive_and_check(1'b0, -8'sd2,   8'sd3);
        drive_and_check(1'b0, 8'sd7,   -8'sd10);
        drive_and_check(1'b1, 8'sd0,    8'sd0);
        drive_and_check(1'b0, 8'sd10,   8'sd10);
        drive_and_check(1'b0, 8'sd127,  8'sd127);
        drive_and_check(1'b0, -8'sd128, 8'sd127);

        $finish;
    end

endmodule
