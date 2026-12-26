require 'rouge'

module Rouge
  module Lexers
    # Vx (https://github.com/vx-lang/Vx).
    # The word lists follow the keyword table in Vx's src/lexer.rs and the
    # VS Code grammar in vscode-vx/syntaxes/vx.tmLanguage.json.
    class Vx < RegexLexer
      title 'Vx'
      desc 'The Vx heterogeneous systems language'
      tag 'vx'
      filenames '*.vx'

      KEYWORDS = %w(
        across as assert break comptime continue else ensures for grad if
        import in invariant jvp let loop macro_rules match mut on requires
        return safe self spawn tasks transfer transfer_async unroll unsafe
        vjp where while
      ).freeze

      DECLARATIONS = %w(enum extern fn impl pub struct trait type).freeze

      # Primitive types, the type names the lexer treats as keywords, and the
      # standard types the editor modes color as types. `void` is a type name
      # the checker resolves, not a keyword, but it reads as a type.
      TYPES = %w(
        i4 i8 i16 i32 i64 i128 i256 u4 u8 u16 u32 u64 u128 u256
        f16 bf16 f32 f64 bool usize isize void
        Topology Memory MemorySpace Ref Verified Distinct DisjointRanges
        Pinned HardwareState Tensor Matrix
      ).freeze

      DEVICES = %w(Host GPU AMX ANE AccCore NPU HostDRAM NPUHBM LocalSRAM).freeze

      IDENT = /[A-Za-z_][A-Za-z0-9_]*/

      state :root do
        rule %r/\s+/, Text
        rule %r(//.*$), Comment::Single
        rule %r/"/, Str::Double, :string

        rule %r/\b(?:true|false)\b/, Keyword::Constant

        rule %r/\b(fn)(\s+)(#{IDENT})/ do
          groups Keyword::Declaration, Text, Name::Function
        end
        rule %r/\b(struct|enum|trait|type)(\s+)(#{IDENT})/ do
          groups Keyword::Declaration, Text, Name::Class
        end

        rule %r/\b(?:#{DECLARATIONS.join('|')})\b/, Keyword::Declaration
        rule %r/\b(?:#{KEYWORDS.join('|')})\b/, Keyword
        rule %r/\b(?:#{TYPES.join('|')})\b/, Keyword::Type
        rule %r/\b(?:#{DEVICES.join('|')})\b/, Name::Constant

        # Numbers, with Vx's optional type suffixes.
        rule %r/\b(?:0x[0-9a-fA-F_]+|0o[0-7_]+|0b[01_]+)(?:[iu](?:4|8|16|32|64|128|256)|usize)?\b/, Num::Hex
        rule %r/\b[0-9][0-9_]*\.[0-9][0-9_]*(?:[eE][+-]?[0-9]+)?(?:bf16|f(?:16|32|64|8e4m3|8e5m2|4e2m1))?\b/, Num::Float
        rule %r/\b[0-9][0-9_]*(?:[eE][+-]?[0-9]+)?(?:[iu](?:4|8|16|32|64|128|256)|usize|bf16|f(?:16|32|64))?\b/, Num::Integer

        rule %r/#{IDENT}!/, Name::Function::Magic
        rule %r/(#{IDENT})(?=\s*\()/, Name::Function
        rule %r/[A-Z][A-Za-z0-9_]*/, Name::Class
        rule IDENT, Name

        rule %r/::|\.\.=?|->|=>/, Punctuation
        rule %r/[-+*\/%=!<>&|^?@$]+/, Operator
        rule %r/[()\[\]{}.,:;']/, Punctuation
      end

      state :string do
        rule %r/\\./, Str::Escape
        rule %r/"/, Str::Double, :pop!
        rule %r/[^"\\]+/, Str::Double
      end
    end
  end
end
