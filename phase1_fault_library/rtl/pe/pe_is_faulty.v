// Input-Stationary PE with storage-cell SEU fault injection. See
// pe_ws_faulty.v for the full fault-model rationale (R2/R6) and the inject-port
// contract; governed by docs/seu_injection_guideline.md (SEU-INJ-SPEC-2.1).
// Here `in_reg` is the HELD operand; `w_reg` streams DOWN; `psum_reg` streams
// RIGHT.
//
//   register = 2'b00 (INPUT)  -> in_reg (HELD for the whole tile): the flip is
//       STORED and persists until the next in_load, because `in_reg <= in_reg`
//       recirculates the struck cell and is therefore NOT an independent write
//       (R6). Every remaining MAC of the tile consumes the corrupted input, so
//       the support is a GEMM row_group {(PE_R, j) : j_tau <= j < NT} whose
//       length decays linearly with the strike cycle. The previous code flipped
//       only the combinational read copy `in_eff` and held the cell golden --
//       a Single Event TRANSIENT on the read path (R3), which is out of scope.
//   register = 2'b01 (WEIGHT) -> w_reg (streaming down): rewritten from w_in
//       every compute posedge; corruption reaches only the PE below.
//   register = 2'b10 (PSUM)   -> psum_reg (streaming right): rewritten from
//       mac(in, w_in, psum_in) every compute posedge; psum_in is independent.
//
// D1 = VARIANT A (R13, R14): identical to pe_ws_faulty.v and mirrored in
// routing.py -- the strike-cycle MAC also consumes the corrupted operand
// (in_eff), so the support starts at j_tau itself.
//
// One always block (legacy pitfall 1). inject_enable=0 == pe_is.v exactly (AP5).

`timescale 1ns/1ps
`default_nettype none

module pe_is_faulty #(
    parameter integer IN_BITS  = 8,
    parameter integer ACC_BITS = 32,
    parameter integer PE_R     = 0,
    parameter integer PE_C     = 0
) (
    input  wire                            clk,
    input  wire                            rst,
    input  wire                            in_load,
    input  wire signed [IN_BITS-1:0]       in_data,
    input  wire signed [IN_BITS-1:0]       w_in,
    input  wire signed [ACC_BITS-1:0]      psum_in,
    output wire signed [IN_BITS-1:0]       w_out,
    output wire signed [ACC_BITS-1:0]      psum_out,

    input  wire        [31:0]              cycle_idx,
    input  wire                            inject_enable,
    input  wire        [31:0]              inject_cycle,
    input  wire        [15:0]              inject_pe_r,
    input  wire        [15:0]              inject_pe_c,
    input  wire        [1:0]               inject_register
);

    localparam [1:0] REG_INPUT  = 2'd0;
    localparam [1:0] REG_WEIGHT = 2'd1;
    localparam [1:0] REG_PSUM   = 2'd2;

    reg signed [IN_BITS-1:0]  in_reg;
    reg signed [IN_BITS-1:0]  w_reg;
    reg signed [ACC_BITS-1:0] psum_reg;

    assign w_out    = w_reg;
    assign psum_out = psum_reg;

    wire inject_now = inject_enable
                   && (cycle_idx == inject_cycle)
                   && (PE_R == inject_pe_r)
                   && (PE_C == inject_pe_c);

    wire signed [IN_BITS-1:0]  mask_in = (inject_now && inject_register == REG_INPUT)
        ? {1'b1, {(IN_BITS-1){1'b0}}} : {IN_BITS{1'b0}};
    wire signed [IN_BITS-1:0]  mask_w  = (inject_now && inject_register == REG_WEIGHT)
        ? {1'b1, {(IN_BITS-1){1'b0}}} : {IN_BITS{1'b0}};
    wire signed [ACC_BITS-1:0] mask_p  = (inject_now && inject_register == REG_PSUM)
        ? {1'b1, {(ACC_BITS-1){1'b0}}} : {ACC_BITS{1'b0}};

    // INPUT SEU, Variant A (R13): the strike-cycle MAC consumes the flipped
    // operand. mask_in is zero on every other cycle, so in_eff == in_reg there.
    wire signed [IN_BITS-1:0]  in_eff = in_reg ^ mask_in;

    wire signed [ACC_BITS-1:0] prod;
    pe_mul #(.IN_BITS(IN_BITS), .ACC_BITS(ACC_BITS)) u_mul (.a(in_eff), .b(w_in), .p(prod));

    wire signed [ACC_BITS-1:0] mac = prod + $signed(psum_in);

    always @(posedge clk) begin
        if (rst) begin
            in_reg   <= {IN_BITS{1'b0}};
            w_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else if (in_load) begin
            // R16: the load MUST stay unmasked -- it is the restoring
            // independent write (same rationale as R15 / AP3).
            in_reg   <= in_data;
            w_reg    <= {IN_BITS{1'b0}};
            psum_reg <= {ACC_BITS{1'b0}};
        end else begin
            in_reg   <= in_reg ^ mask_in; // INPUT: SEU stored; persists until the next in_load
            w_reg    <= w_in ^ mask_w;    // WEIGHT: streaming SEU, overwritten from w_in next cycle
            psum_reg <= mac ^ mask_p;     // PSUM: streaming SEU, overwritten from psum_in next cycle
        end
    end

endmodule

`default_nettype wire
