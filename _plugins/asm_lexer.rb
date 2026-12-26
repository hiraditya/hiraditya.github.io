require 'rouge'

module Rouge
  module Lexers
    # Compiler and disassembler listings: Apple and ELF AArch64, x86-64 AT&T,
    # PTX and SASS. Rouge has no GAS lexer, so posts that tag blocks
    # `assembly` or `asm` would otherwise render as plain text.
    #
    # Comment syntax differs by target: `;` on Apple AArch64, `#` on x86-64,
    # `//` in PTX and in the pseudo-assembly some posts use. On AArch64 `#`
    # also starts an immediate (`#16`), so `#` is a comment only when a space
    # or the end of the line follows it.
    class Assembly < RegexLexer
      title 'Assembly'
      desc 'Assembly listings (AArch64, x86-64 AT&T, PTX, SASS)'
      tag 'assembly'
      aliases 'asm'

      SYMBOL = /[A-Za-z_.$][\w.$@]*/

      # AArch64 shifts, extends and condition codes.
      AARCH64_OPERAND_WORDS = %w(
        lsl lsr asr ror msl uxtb uxth uxtw uxtx sxtb sxth sxtw sxtx
        eq ne cs hs cc lo mi pl vs vc hi ls ge lt gt le al nv
      ).freeze

      state :comment do
        rule %r(//.*$), Comment::Single
        rule %r/;(?=[ \t]*$)/, Punctuation   # PTX and SASS end statements with `;`.
        rule %r/;.*$/, Comment::Single
        rule %r/#(?=[ \t]|$).*$/, Comment::Single
      end

      # The start of a line: labels, directives, predicates and the mnemonic.
      state :root do
        rule %r/\n/, Text
        rule %r/[ \t]+/, Text
        mixin :comment
        rule %r/#[A-Za-z_]\w*.*$/, Comment::Preproc
        rule %r/\.\.\./, Comment::Single
        rule %r/[{}]/, Punctuation
        rule %r/@!?\w+/, Keyword::Pseudo           # SASS / PTX guard predicate
        rule %r/(#{SYMBOL})(:)/ do
          groups Name::Label, Punctuation
        end
        rule %r/\.[A-Za-z_][\w.]*/, Name::Attribute, :operands  # directive
        # `R4 = load.word (R2+#4)` in VLIW pseudo-assembly.
        rule %r/#{SYMBOL}(?=[ \t]*=[^=])/, Name::Constant
        rule %r/=/, Operator, :operands
        rule %r/[A-Za-z_][\w.]*/, Keyword, :operands  # mnemonic
        rule %r/[(),!]/, Punctuation
      end

      state :operands do
        rule %r/\n/, Text, :pop!
        rule %r/[ \t]+/, Text
        mixin :comment

        # Registers.
        rule %r/%[A-Za-z_]\w*/, Name::Constant                     # x86 AT&T, PTX
        rule %r/\b[xwqdshbvz]\d{1,2}(?:\.\d*[bhsdq])?\b/, Name::Constant   # AArch64
        rule %r/\b(?:sp|wsp|xzr|wzr|lr|fp|pc)\b/, Name::Constant
        rule %r/\b(?:R\d+|UR\d+|P\d|UP\d|PT|RZ|URZ)\b/, Name::Constant  # SASS
        rule %r/\b(?:#{AARCH64_OPERAND_WORDS.join('|')})\b/, Keyword::Pseudo

        # Immediates.
        rule %r/[#$]-?0x\h+/, Num::Hex
        rule %r/[#$]-?\d+(?:\.\d+)?/, Num::Integer
        rule %r/-?0x\h+\b/, Num::Hex
        rule %r/-?\d+\b/, Num::Integer

        rule %r/\.?L(?:BB|loh|tmp|func|exception)[\w$]*/, Name::Label
        rule %r/\.[A-Za-z_][\w.]*/, Name::Attribute               # PTX type, `.entry`
        rule SYMBOL, Name::Function
        rule %r/[-+*\/<>=|&^~]/, Operator
        rule %r/[\[\](){},!:]/, Punctuation
      end
    end
  end
end
