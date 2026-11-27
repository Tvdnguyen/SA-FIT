// Gate 9 testbench for the IS faulty PE. Mirrors tb_pe_is.v's sequence;
// plusargs accepted are identical to tb_pe_ws_faulty.v.

`timescale 1ns/1ps

module tb_pe_is_faulty;

    localparam integer IN_BITS  = 8;
    localparam integer ACC_BITS = 32;

    reg                            clk;
    reg                            rst;
    reg                            in_load;
    reg  signed [IN_BITS-1:0]      in_data;
    reg  signed [IN_BITS-1:0]      w_in;
    reg  signed [ACC_BITS-1:0]     psum_in;
    wire signed [IN_BITS-1:0]      w_out;
    wire signed [ACC_BITS-1:0]     psum_out;

    reg  [31:0] cycle_idx;
    reg         inject_enable;
    reg  [31:0] inject_cycle;
    reg  [15:0] inject_pe_r;
    reg  [15:0] inject_pe_c;
    reg  [1:0]  inject_register;

    integer step;
    integer tmp;

    pe_is_faulty #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS),
                   .PE_R(0), .PE_C(0)) dut (
        .clk(clk), .rst(rst),
        .in_load(in_load), .in_data(in_data),
        .w_in(w_in), .psum_in(psum_in),
        .w_out(w_out), .psum_out(psum_out),
        .cycle_idx(cycle_idx),
        .inject_enable(inject_enable),
        .inject_cycle(inject_cycle),
        .inject_pe_r(inject_pe_r),
        .inject_pe_c(inject_pe_c),
        .inject_register(inject_register)
    );

    always #5 clk = ~clk;

    task drive_and_check;
        input        next_in_load;
        input signed [IN_BITS-1:0]  next_in_data;
        input signed [IN_BITS-1:0]  next_w_in;
        input signed [ACC_BITS-1:0] next_psum_in;
        begin
            cycle_idx = step + 1;
            in_load = next_in_load;
            in_data = next_in_data;
            w_in    = next_w_in;
            psum_in = next_psum_in;
            @(posedge clk); #1;
            step = step + 1;
            $display("STEP %0d w_out=%0d psum_out=%0d",
                     step, $signed(w_out), $signed(psum_out));
            // SEU-INJ-SPEC-2.1 V1/V2 read-back — see tb_pe_ws_faulty.v.
            $display("REGS %0d in_reg=%0d w_reg=%0d psum_reg=%0d",
                     step, $signed(dut.in_reg), $signed(dut.w_reg),
                     $signed(dut.psum_reg));
        end
    endtask

    initial begin
        clk     = 1'b0;
        rst     = 1'b1;
        in_load = 1'b0;
        in_data = '0;
        w_in    = '0;
        psum_in = '0;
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
