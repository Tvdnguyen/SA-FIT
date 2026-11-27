// Gate 11 testbench for the IS faulty systolic array.
//
// Same stimulus as tb_sa_is.v (Gate 2). +INJECT_EN=0 ⇒ golden output;
// +INJECT_EN=1 ⇒ MSB-flip at the targeted (PE, register, cycle_idx).
//
// Plusargs: see tb_sa_ws_faulty.v.

`timescale 1ns/1ps

module tb_sa_is_faulty;

    parameter integer PE_ROWS  = 4;
    parameter integer PE_COLS  = 4;
    parameter integer N_TILE   = 4;
    localparam integer IN_BITS  = 8;
    localparam integer ACC_BITS = 32;

    reg                                          clk;
    reg                                          rst;
    reg                                          in_load;
    reg  signed [PE_ROWS*PE_COLS*IN_BITS-1:0]    in_bus;
    reg  signed [PE_COLS*IN_BITS-1:0]            w_bus;
    wire signed [PE_ROWS*ACC_BITS-1:0]           psum_bus;

    reg  [31:0] cycle_idx;
    reg         inject_enable;
    reg  [31:0] inject_cycle;
    reg  [15:0] inject_pe_r;
    reg  [15:0] inject_pe_c;
    reg  [1:0]  inject_register;

    sa_is_faulty #(
        .PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS),
        .IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)
    ) dut (
        .clk(clk), .rst(rst),
        .in_load(in_load),
        .in_bus(in_bus),
        .w_bus(w_bus),
        .psum_bus(psum_bus),
        .cycle_idx(cycle_idx),
        .inject_enable(inject_enable),
        .inject_cycle(inject_cycle),
        .inject_pe_r(inject_pe_r),
        .inject_pe_c(inject_pe_c),
        .inject_register(inject_register)
    );

    always #5 clk = ~clk;

    reg [8191:0] vcd_filename;
    initial begin
        if ($value$plusargs("VCD=%s", vcd_filename)) begin
            $dumpfile(vcd_filename);
            $dumpvars(0, tb_sa_is_faulty);
        end
    end

    reg signed [IN_BITS-1:0]  A_flat [0:PE_ROWS*PE_COLS-1];
    reg signed [IN_BITS-1:0]  B_flat [0:PE_COLS*N_TILE-1];
    reg signed [ACC_BITS-1:0] O_out  [0:PE_ROWS*N_TILE-1];

    integer cycle;
    integer rj, ci, ji;
    integer j_capture;
    integer fout;
    integer last_cycle;
    integer tmp;

    initial begin
        clk     = 1'b0;
        rst     = 1'b1;
        in_load = 1'b0;
        in_bus  = '0;
        w_bus   = '0;
        cycle_idx       = 32'd0;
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

        for (rj = 0; rj < PE_ROWS; rj = rj + 1)
            for (ji = 0; ji < N_TILE; ji = ji + 1)
                O_out[rj*N_TILE + ji] = 0;

        $readmemh("inputs.mem",  A_flat);
        $readmemh("weights.mem", B_flat);

        for (rj = 0; rj < PE_ROWS; rj = rj + 1)
            for (ci = 0; ci < PE_COLS; ci = ci + 1)
                in_bus[(rj*PE_COLS+ci+1)*IN_BITS-1 -: IN_BITS] = A_flat[rj*PE_COLS+ci];

        // Release reset.
        @(posedge clk); #1;
        rst = 1'b0;

        // in_load posedge: cycle_idx = 1.
        cycle_idx = 32'd1;
        in_load   = 1'b1;
        w_bus     = '0;
        @(posedge clk); #1;
        in_load   = 1'b0;

        // Compute phase: cycle_idx = k+2 at the k-th compute posedge.
        last_cycle = N_TILE + PE_ROWS + PE_COLS - 2;
        for (cycle = 0; cycle < last_cycle; cycle = cycle + 1) begin
            cycle_idx = cycle + 2;
            w_bus = '0;
            for (ci = 0; ci < PE_COLS; ci = ci + 1) begin
                if ((cycle - ci) >= 0 && (cycle - ci) < N_TILE) begin
                    w_bus[(ci+1)*IN_BITS-1 -: IN_BITS] = B_flat[ci*N_TILE + (cycle - ci)];
                end
            end

            @(posedge clk); #1;

            for (rj = 0; rj < PE_ROWS; rj = rj + 1) begin
                j_capture = cycle - rj - PE_COLS + 1;
                if (j_capture >= 0 && j_capture < N_TILE) begin
                    O_out[rj*N_TILE + j_capture] =
                        $signed(psum_bus[(rj+1)*ACC_BITS-1 -: ACC_BITS]);
                end
            end
        end

        fout = $fopen("output.txt", "w");
        if (fout == 0) begin
            $display("ERROR: cannot open output.txt for write");
            $finish;
        end
        for (rj = 0; rj < PE_ROWS; rj = rj + 1)
            for (ji = 0; ji < N_TILE; ji = ji + 1)
                $fwrite(fout, "%0d\n", $signed(O_out[rj*N_TILE + ji]));
        $fclose(fout);

        $display("SIM_DONE PE_ROWS=%0d PE_COLS=%0d N_TILE=%0d cycles=%0d",
                 PE_ROWS, PE_COLS, N_TILE, last_cycle);
        $finish;
    end

endmodule
