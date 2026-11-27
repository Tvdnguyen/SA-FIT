// Monte Carlo testbench of the FPGA replay design: fv_core, the core that runs
// on the PYNQ-Z2, without its AXI wrapper.
//
// Program file (+PROG=<file>), one block per pass, every number hex:
//   len inj_en inj_cycle inj_pe inj_reg inj_bit inj_copy nstat lanes L
//   then nstat stationary words, then lanes*L streamed words, lane-major
// (fv_pack.stationary_words and fv_pack.stream_words of the pass).
//
// The length, the injection registers and the start go through the core's
// write port, one word per clock, as on the board. The stationary words and
// the streamed vectors are put straight into the core's stationary register
// and stream memories, and the output words are taken where the core captures
// them into its output memories (WS, IS) or final accumulators (OS): on the
// board the bus only moves these words, so the array runs the same pass, and a
// pass costs its own clocks instead of about 3,000 bus clocks.
//
// After each pass the testbench appends to fv_out.txt the output words in the
// order of fv_pack.output_addresses, so that fv_pack.unpack_output decodes
// them. With -DTMR the core is fv_core_tmr, whose PEs in HSET are triplicated,
// and inj_copy selects the copy that the upset flips.

`timescale 1ns/1ps

module tb_fv_mc;

    parameter integer DF       = 0;
    parameter integer PE_ROWS  = 8;
    parameter integer PE_COLS  = 8;
    parameter integer DEPTH    = 512;
    parameter integer ACC_BITS = 32;
    parameter [PE_ROWS*PE_COLS-1:0] HSET = {(PE_ROWS*PE_COLS){1'b0}};

    localparam integer IN_BITS = 8;
    localparam integer SW      = (DF == 0) ? PE_ROWS * IN_BITS
                               : (DF == 1) ? PE_COLS * IN_BITS
                               :             (PE_ROWS + PE_COLS) * IN_BITS;
    localparam integer SLANES  = (SW + 31) / 32;
    localparam integer NPE     = PE_ROWS * PE_COLS;
    localparam integer STATW   = (NPE + 3) / 4;
    localparam integer OLANES  = (DF == 0) ? PE_COLS : (DF == 1) ? PE_ROWS : 1;

    reg         clk = 1'b0;
    always #5 clk = ~clk;
    reg         resetn = 1'b0;
    reg         bus_we = 1'b0;
    reg  [18:0] bus_waddr = 19'd0;
    reg  [31:0] bus_wdata = 32'd0;
    wire [31:0] bus_rdata;

`ifdef TMR
    fv_core_tmr #(.DF(DF), .PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS), .DEPTH(DEPTH), .ACC_BITS(ACC_BITS),
                  .HSET(HSET)) dut (
`else
    fv_core #(.DF(DF), .PE_ROWS(PE_ROWS), .PE_COLS(PE_COLS), .DEPTH(DEPTH), .ACC_BITS(ACC_BITS)) dut (
`endif
        .clk(clk), .resetn(resetn), .bus_we(bus_we), .bus_waddr(bus_waddr), .bus_wdata(bus_wdata),
        .bus_raddr(19'd0), .bus_rdata(bus_rdata));

    reg [31:0]         sbuf [0:SLANES*DEPTH-1];   // streamed words of the pass, lane l from l*DEPTH
    reg [31:0]         obuf [0:OLANES*DEPTH-1];   // output words, lane l from l*DEPTH
    reg [STATW*32-1:0] statv;
    integer            nload = 0;
    event              load_ev;

    genvar gl;
    generate
        for (gl = 0; gl < SLANES; gl = gl + 1) begin : g_sl
            integer kk;
            always @(load_ev)
                for (kk = 0; kk < nload; kk = kk + 1)
                    dut.g_smem[gl].mem[kk] = sbuf[gl*DEPTH + kk];
        end
        // The core writes psum32 into lane l of its output memory at cap_addr
        // whenever cap_we is high; the same edge writes the same word here.
        if (DF != 2) begin : g_ol
            for (gl = 0; gl < OLANES; gl = gl + 1) begin : g_lane
                always @(posedge clk)
                    if (dut.cap_we) obuf[gl*DEPTH + dut.cap_addr] <= dut.psum32[gl*32 +: 32];
            end
        end
    endgenerate

    task wr(input [11:0] index, input [31:0] d);
        begin
            bus_we = 1'b1; bus_waddr = {7'd0, index}; bus_wdata = d;
            @(negedge clk);
            bus_we = 1'b0;
        end
    endtask

    reg [8191:0] prog_name;
    integer      fd, fo, n, i, runs, guard;
    reg [31:0]   len, inj_en, inj_cycle, inj_pe, inj_reg, inj_bit, inj_copy, nstat, lanes, L, w;

    initial begin
        if (!$value$plusargs("PROG=%s", prog_name)) prog_name = "fv_prog.txt";
        fd = $fopen(prog_name, "r");
        if (fd == 0) begin
            $display("ERROR: cannot open program");
            $finish;
        end
        fo = $fopen("fv_out.txt", "w");
        repeat (4) @(negedge clk);
        resetn = 1'b1;
        @(negedge clk);
        runs = 0;
        while (!$feof(fd)) begin
            n = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h\n", len, inj_en, inj_cycle, inj_pe, inj_reg,
                        inj_bit, inj_copy, nstat, lanes, L);
            if (n == 10) begin
                if (lanes != SLANES || nstat > STATW || L > DEPTH || L != len + PE_ROWS + PE_COLS - 2) begin
                    $display("ERROR: block %0d does not fit the core", runs);
                    $finish;
                end
                statv = {(STATW*32){1'b0}};
                for (i = 0; i < nstat; i = i + 1) begin
                    n = $fscanf(fd, "%h\n", w);
                    statv[i*32 +: 32] = w;
                end
                for (i = 0; i < lanes * L; i = i + 1) begin
                    n = $fscanf(fd, "%h\n", w);
                    sbuf[(i / L) * DEPTH + (i % L)] = w;
                end
                dut.stat = statv;
                nload = L;
                -> load_ev;
                wr(12'd1, len);
                wr(12'd3, inj_cycle);
                wr(12'd4, inj_pe);
                wr(12'd5, inj_reg);
                wr(12'd6, inj_bit);
`ifdef TMR
                wr(12'd11, inj_copy);
`endif
                wr(12'd2, inj_en);
                wr(12'd0, 32'd1);
                guard = 0;
                while (!dut.busy && guard < 8) begin
                    @(negedge clk);
                    guard = guard + 1;
                end
                if (!dut.busy) begin
                    $display("ERROR: pass %0d did not start", runs);
                    $finish;
                end
                while (dut.busy) @(negedge clk);
                if (DF == 2) begin
                    for (i = 0; i < NPE; i = i + 1)
                        $fwrite(fo, "%08x\n", dut.fin[i*32 +: 32]);
                end else begin
                    for (i = 0; i < OLANES * L; i = i + 1)
                        $fwrite(fo, "%08x\n", obuf[(i / L) * DEPTH + (i % L)]);
                end
                runs = runs + 1;
            end
        end
        $fclose(fo);
        $fclose(fd);
        $display("FV_DONE runs=%0d", runs);
        $finish;
    end

endmodule
