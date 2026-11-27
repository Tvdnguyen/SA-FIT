// One input-stationary pass on the SED-RZ array with an upset in a bound register.
//
// Compile with -D ROWS=<r> -D COLS=<c> -D NT=<streamed columns> -D PSET_HEX=<r*c-bit hex>.
// The stimulus and cycle numbering are those of the Phase 1 IS testbench
// (tb_sa_is_faulty.v): cycle_idx 1 is the in_load posedge and the k-th compute
// posedge has cycle_idx k + 2. The bounds (+LO, +HI, 32-bit two's complement in
// hex) are loaded during reset. With
// +INJ_EN=1, bit +INJ_BIT of Min (+INJ_REG=0) or Max (+INJ_REG=1) flips right
// after the posedge whose cycle_idx is +INJ_CYCLE and stays flipped, as a stored
// upset does until the next load. output.txt holds the R x NT outputs, row major.

`timescale 1ns/1ps

module tb_bounds_upset;

    localparam integer R  = `ROWS;
    localparam integer C  = `COLS;
    localparam integer N_TILE = `NT;
    localparam integer IB = 8;
    localparam integer AB = 32;
    localparam [R*C-1:0] PSET = `PSET_HEX;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg in_load = 1'b0;
    reg rc_load = 1'b0;
    reg signed [AB-1:0] rc_min = 0;
    reg signed [AB-1:0] rc_max = 0;
    reg  [R*C*IB-1:0] in_bus = 0;
    reg  [C*IB-1:0]   w_bus = 0;
    wire [R*AB-1:0]   psum_bus;
    wire err;

    sa_is_p #(.PE_ROWS(R), .PE_COLS(C), .KIND(3), .PSET(PSET)) dut (
        .clk(clk), .rst(rst), .in_load(in_load), .in_bus(in_bus), .w_bus(w_bus),
        .psum_bus(psum_bus), .rc_load(rc_load), .rc_min(rc_min), .rc_max(rc_max), .err(err));

    always #5 clk = ~clk;

    reg signed [IB-1:0] A_flat [0:R*C-1];
    reg signed [IB-1:0] B_flat [0:C*N_TILE-1];
    reg signed [AB-1:0] O_out  [0:R*N_TILE-1];

    reg  [31:0] cycle_idx = 0;
    integer inj_en = 0, inj_cycle = 0, inj_reg = 0, inj_bit = 0, lo_arg = 0, hi_arg = 0;
    integer cycle, rj, ci, ji, j_capture, last_cycle, fout;

    always @(posedge clk) if (inj_en != 0 && cycle_idx == inj_cycle) begin
        #0.5;
        if (inj_reg == 0) dut.lo = dut.lo ^ (32'sd1 << inj_bit);
        else              dut.hi = dut.hi ^ (32'sd1 << inj_bit);
    end

    initial begin
        if (!$value$plusargs("LO=%h", lo_arg)) begin $display("ERROR: +LO missing"); $finish; end
        if (!$value$plusargs("HI=%h", hi_arg)) begin $display("ERROR: +HI missing"); $finish; end
        if ($value$plusargs("INJ_EN=%d", inj_en)) ;
        if ($value$plusargs("INJ_CYCLE=%d", inj_cycle)) ;
        if ($value$plusargs("INJ_REG=%d", inj_reg)) ;
        if ($value$plusargs("INJ_BIT=%d", inj_bit)) ;
        for (rj = 0; rj < R * N_TILE; rj = rj + 1) O_out[rj] = 0;
        $readmemh("inputs.mem", A_flat);
        $readmemh("weights.mem", B_flat);
        for (rj = 0; rj < R; rj = rj + 1)
            for (ci = 0; ci < C; ci = ci + 1)
                in_bus[(rj*C+ci+1)*IB-1 -: IB] = A_flat[rj*C+ci];

        rc_min = lo_arg;
        rc_max = hi_arg;
        rc_load = 1'b1;
        @(posedge clk); #1;
        rst = 1'b0;
        rc_load = 1'b0;

        cycle_idx = 1;
        in_load = 1'b1;
        w_bus = 0;
        @(posedge clk); #1;
        in_load = 1'b0;

        last_cycle = N_TILE + R + C - 2;
        for (cycle = 0; cycle < last_cycle; cycle = cycle + 1) begin
            cycle_idx = cycle + 2;
            w_bus = 0;
            for (ci = 0; ci < C; ci = ci + 1)
                if ((cycle - ci) >= 0 && (cycle - ci) < N_TILE)
                    w_bus[(ci+1)*IB-1 -: IB] = B_flat[ci*N_TILE + (cycle - ci)];
            @(posedge clk); #1;
            for (rj = 0; rj < R; rj = rj + 1) begin
                j_capture = cycle - rj - C + 1;
                if (j_capture >= 0 && j_capture < N_TILE)
                    O_out[rj*N_TILE + j_capture] = $signed(psum_bus[(rj+1)*AB-1 -: AB]);
            end
        end

        fout = $fopen("output.txt", "w");
        for (rj = 0; rj < R * N_TILE; rj = rj + 1) $fwrite(fout, "%0d\n", O_out[rj]);
        $fclose(fout);
        $display("SIM_DONE lo=%0d hi=%0d inj=%0d cycle=%0d reg=%0d bit=%0d",
                 lo_arg, hi_arg, inj_en, inj_cycle, inj_reg, inj_bit);
        $finish;
    end

endmodule
