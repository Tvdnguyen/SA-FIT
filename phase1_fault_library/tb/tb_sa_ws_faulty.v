// Gate 11 testbench for the WS faulty systolic array.
//
// Drives the same stimulus as tb_sa_ws.v (Gate 2) so that with `+INJECT_EN=0`
// the produced output.txt is bit-identical to the golden TB (regression).
// With `+INJECT_EN=1` it advances `cycle_idx` and broadcasts inject controls
// to the SA, so the targeted PE flips the chosen register's MSB at the
// chosen cycle.
//
// Plusargs (all optional; defaults give golden behavior):
//   +INJECT_EN=0|1         (default 0)
//   +INJECT_CYCLE=<N>      (default 0)   global cycle_idx, 1 = w_load posedge
//   +INJECT_REG=0|1|2      (0=INPUT, 1=WEIGHT, 2=PSUM)  (default 0)
//   +INJECT_PE_R=<N>       (default 0)
//   +INJECT_PE_C=<N>       (default 0)

`timescale 1ns/1ps

module tb_sa_ws_faulty;

    parameter integer PE_ROWS  = 4;
    parameter integer PE_COLS  = 4;
    parameter integer M_TILE   = 4;
    localparam integer IN_BITS  = 8;
    localparam integer ACC_BITS = 32;

    reg                                          clk;
    reg                                          rst;
    reg                                          w_load;
    reg  signed [PE_ROWS*PE_COLS*IN_BITS-1:0]    w_bus;
    reg  signed [PE_ROWS*IN_BITS-1:0]            a_bus;
    wire signed [PE_COLS*ACC_BITS-1:0]           psum_bus;

    reg  [31:0] cycle_idx;
    reg         inject_enable;
    reg  [31:0] inject_cycle;
    reg  [15:0] inject_pe_r;
    reg  [15:0] inject_pe_c;
    reg  [1:0]  inject_register;

    sa_ws_faulty #(
        .PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS),
        .IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)
    ) dut (
        .clk(clk), .rst(rst),
        .w_load(w_load),
        .w_bus(w_bus),
        .a_bus(a_bus),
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
            $dumpvars(0, tb_sa_ws_faulty);
        end
    end

    reg signed [IN_BITS-1:0]  W_flat [0:PE_ROWS*PE_COLS-1];
    reg signed [IN_BITS-1:0]  A_flat [0:M_TILE*PE_ROWS-1];
    reg signed [ACC_BITS-1:0] O_out  [0:M_TILE*PE_COLS-1];

    integer cycle;
    integer mi, ri, ci;
    integer m_capture;
    integer fout;
    integer last_cycle;
    integer tmp;

    initial begin
        clk    = 1'b0;
        rst    = 1'b1;
        w_load = 1'b0;
        w_bus  = '0;
        a_bus  = '0;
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

        for (mi = 0; mi < M_TILE; mi = mi + 1)
            for (ci = 0; ci < PE_COLS; ci = ci + 1)
                O_out[mi*PE_COLS + ci] = 0;

        $readmemh("weights.mem", W_flat);
        $readmemh("inputs.mem",  A_flat);

        for (ri = 0; ri < PE_ROWS; ri = ri + 1)
            for (ci = 0; ci < PE_COLS; ci = ci + 1)
                w_bus[(ri*PE_COLS+ci+1)*IN_BITS-1 -: IN_BITS] = W_flat[ri*PE_COLS+ci];

        // Release reset.
        @(posedge clk); #1;
        rst = 1'b0;

        // Load phase: cycle_idx = 1 at the w_load posedge.
        cycle_idx = 32'd1;
        w_load    = 1'b1;
        a_bus     = '0;
        @(posedge clk); #1;
        w_load    = 1'b0;

        // Compute phase: cycle_idx = k+2 for the k-th compute posedge.
        last_cycle = M_TILE + PE_ROWS + PE_COLS - 2;
        for (cycle = 0; cycle < last_cycle; cycle = cycle + 1) begin
            cycle_idx = cycle + 2;
            a_bus = '0;
            for (ri = 0; ri < PE_ROWS; ri = ri + 1) begin
                if ((cycle - ri) >= 0 && (cycle - ri) < M_TILE) begin
                    a_bus[(ri+1)*IN_BITS-1 -: IN_BITS] = A_flat[(cycle-ri)*PE_ROWS + ri];
                end
            end

            @(posedge clk); #1;

            for (ci = 0; ci < PE_COLS; ci = ci + 1) begin
                m_capture = cycle - PE_ROWS + 1 - ci;
                if (m_capture >= 0 && m_capture < M_TILE) begin
                    O_out[m_capture*PE_COLS + ci] =
                        $signed(psum_bus[(ci+1)*ACC_BITS-1 -: ACC_BITS]);
                end
            end
        end

        fout = $fopen("output.txt", "w");
        if (fout == 0) begin
            $display("ERROR: cannot open output.txt for write");
            $finish;
        end
        for (mi = 0; mi < M_TILE; mi = mi + 1)
            for (ci = 0; ci < PE_COLS; ci = ci + 1)
                $fwrite(fout, "%0d\n", $signed(O_out[mi*PE_COLS + ci]));
        $fclose(fout);

        $display("SIM_DONE PE_ROWS=%0d PE_COLS=%0d M_TILE=%0d cycles=%0d",
                 PE_ROWS, PE_COLS, M_TILE, last_cycle);
        $finish;
    end

endmodule
