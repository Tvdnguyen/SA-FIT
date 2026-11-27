// Functional check of the protected arrays against the plain one.
//
// Compile with one of -D DF_WS / DF_IS / DF_OS and -D ROWS=<r> -D COLS=<c>.
// Five arrays see the same random stimulus: the plain array, TMR, DMR and
// ICECS with the unloaded (full INT32) range on the PEs of PSET, and ICECS with
// the range [0, 0]. Without upsets the first four must agree bit for bit and DMR
// must stay silent; under [0, 0] every protected PE must emit zero. Then one
// copy of a protected accumulator bit is flipped: TMR must still agree, DMR
// must raise err. Flipping the same bit of the plain array must change its
// output, which shows the flips land.

`timescale 1ns/1ps
`default_nettype none

module tb_protect;

    localparam integer R  = `ROWS;
    localparam integer C  = `COLS;
    localparam integer IB = 8;
    localparam integer AB = 32;
    localparam [R*C-1:0] ONE  = 1;
    localparam [R*C-1:0] PSET = ONE | (ONE << (C + 1)) | (ONE << (R*C - 1));
    localparam integer PR = 1, PC = 1;          // a PE of PSET, struck below
    localparam integer BIT = 20;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg ld  = 1'b0;
    reg rc_load = 1'b0;
    integer seed = 20261010;

`ifdef DF_WS
    localparam integer W1 = R*C*IB, W2 = R*IB, WO = C*AB;
    `define PORTS(o, e) (.clk(clk), .rst(rst), .w_load(ld), .w_bus(bus1), .a_bus(bus2), .psum_bus(o), .rc_load(rc_load), .rc_min(32'sd0), .rc_max(32'sd0), .err(e))
    `define SA sa_ws_p
`elsif DF_IS
    localparam integer W1 = R*C*IB, W2 = C*IB, WO = R*AB;
    `define PORTS(o, e) (.clk(clk), .rst(rst), .in_load(ld), .in_bus(bus1), .w_bus(bus2), .psum_bus(o), .rc_load(rc_load), .rc_min(32'sd0), .rc_max(32'sd0), .err(e))
    `define SA sa_is_p
`else
    localparam integer W1 = R*IB, W2 = C*IB, WO = R*C*AB;
    `define PORTS(o, e) (.clk(clk), .rst(rst), .clear(ld), .a_bus(bus1), .b_bus(bus2), .psum_bus(o), .rc_load(rc_load), .rc_min(32'sd0), .rc_max(32'sd0), .err(e))
    `define SA sa_os_p
`endif
    reg  [W1-1:0] bus1 = {W1{1'b0}};
    reg  [W2-1:0] bus2 = {W2{1'b0}};
    wire [WO-1:0] o_ref, o_ref2, o_tmr, o_dmr, o_icw, o_icn;
    wire e_ref, e_ref2, e_tmr, e_dmr, e_icw, e_icn;

    `SA #(.PE_ROWS(R), .PE_COLS(C), .KIND(0), .PSET(PSET)) u_ref  `PORTS(o_ref,  e_ref);
    `SA #(.PE_ROWS(R), .PE_COLS(C), .KIND(0), .PSET(PSET)) u_ref2 `PORTS(o_ref2, e_ref2);
    `SA #(.PE_ROWS(R), .PE_COLS(C), .KIND(1), .PSET(PSET)) u_tmr  `PORTS(o_tmr,  e_tmr);
    `SA #(.PE_ROWS(R), .PE_COLS(C), .KIND(2), .PSET(PSET)) u_dmr  `PORTS(o_dmr,  e_dmr);
    // ICECS with the range never loaded: the check passes every INT32 value.
    `SA #(.PE_ROWS(R), .PE_COLS(C), .KIND(3), .PSET(PSET)) u_icw (.clk(clk), .rst(rst),
`ifdef DF_WS
        .w_load(ld), .w_bus(bus1), .a_bus(bus2),
`elsif DF_IS
        .in_load(ld), .in_bus(bus1), .w_bus(bus2),
`else
        .clear(ld), .a_bus(bus1), .b_bus(bus2),
`endif
        .psum_bus(o_icw), .rc_load(1'b0), .rc_min(32'sd0), .rc_max(32'sd0), .err(e_icw));
    `SA #(.PE_ROWS(R), .PE_COLS(C), .KIND(3), .PSET(PSET)) u_icn `PORTS(o_icn, e_icn);

    always #5 clk = ~clk;

    integer cyc = 0, k, bad = 0, flips_seen = 0, dmr_seen = 0, icn_bad = 0;
    integer fault_cyc = 60;
    reg fault_on = 1'b0;
    reg ft, fd, fr;

    initial begin
        #200;
        forever begin
            @(negedge clk);
            rst = (cyc < 2);
            rc_load = (cyc == 3);
            ld  = (cyc % 16 == 2);
`ifdef DF_OS
            for (k = 0; k < W1 / 32; k = k + 1) bus1[k*32 +: 32] = $random(seed);
`else
            if (ld) for (k = 0; k < W1 / 32; k = k + 1) bus1[k*32 +: 32] = $random(seed);
`endif
            for (k = 0; k < W2 / 32; k = k + 1) bus2[k*32 +: 32] = $random(seed);
            if (cyc == fault_cyc) begin
                fault_on = 1'b1;
                // The flipped value is captured first: forcing a flop to its own
                // complement would be a combinational loop.
                ft = ~u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[BIT].g_tmr.r1;
                fd = ~u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_p.g_bit[BIT].g_dmr.r1;
                fr = ~u_ref2.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[BIT].g_one.r;
                force u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[BIT].g_tmr.r1 = ft;
                force u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_p.g_bit[BIT].g_dmr.r1 = fd;
                force u_ref2.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[BIT].g_one.r = fr;
            end
            if (cyc == fault_cyc + 1) begin
                release u_tmr.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[BIT].g_tmr.r1;
                release u_dmr.g_row[PR].g_col[PC].pe_inst.g_dmr.u_p.g_bit[BIT].g_dmr.r1;
                release u_ref2.g_row[PR].g_col[PC].pe_inst.g_h.u_p.g_bit[BIT].g_one.r;
            end
            cyc = cyc + 1;
        end
    end

    always @(posedge clk) if (cyc > 3) begin
        #1;
        if (o_tmr !== o_ref) begin bad = bad + 1; if (bad < 4) $display("TMR differs at %0d", cyc); end
        if (o_dmr !== o_ref) begin bad = bad + 1; if (bad < 4) $display("DMR differs at %0d", cyc); end
        if (o_icw !== o_ref) begin bad = bad + 1; if (bad < 4) $display("ICECS(wide) differs at %0d", cyc); end
        if (!fault_on && e_dmr) begin bad = bad + 1; $display("DMR err without upset at %0d", cyc); end
        if (fault_on && e_dmr) dmr_seen = dmr_seen + 1;
        if (o_ref2 !== o_ref) flips_seen = flips_seen + 1;
        if (u_icn.g_row[PR].g_col[PC].pe_inst.psum_out !== 0) icn_bad = icn_bad + 1;
        if (cyc == 400) begin
            if (bad == 0 && dmr_seen > 0 && flips_seen > 0 && icn_bad == 0)
                $display("PROTECT_PASS: %0d cycles, DMR flagged %0d, plain array upset visible %0d cycles",
                         cyc, dmr_seen, flips_seen);
            else
                $display("PROTECT_FAIL: bad=%0d dmr_seen=%0d flips_seen=%0d icn_bad=%0d",
                         bad, dmr_seen, flips_seen, icn_bad);
            $finish;
        end
    end

endmodule

`default_nettype wire
