-- md stays plain for GitHub; here it becomes a LaTeX article.
local first = true
local function tex(b) return pandoc.write(pandoc.Pandoc({b}), "latex") end
local function starts(b, w) return b and b.t == "Para" and b.content[1] and b.content[1].t == "Strong" and pandoc.utils.stringify(b.content[1]):sub(1, #w) == w end
-- the picture as lines (figs.py writes a PDF beside the PNG) if it is there
local function drawing(src)
  local lines = src:gsub("%.png$", ".pdf"); local f = io.open(lines)
  if f then f:close(); return lines end
  return src
end
function Pandoc(doc)
  doc = doc:walk({CodeBlock = function(c) if c.classes[1] == "math" then return pandoc.Para({pandoc.Math("DisplayMath", c.text)}) end end})
  doc = doc:walk({Link = function(l) if not l.target:match("^https?:") and not l.target:match("^#") then l.target = "https://github.com/arivero/selfupdate/blob/lwteacher/" .. l.target:gsub("^%.%./", ""):gsub("^([^/]+)$", "paper/%1") end return l end})
  local out, B, i = {}, doc.blocks, 1
  while i <= #B do
    local b = B[i]
    if b.t == "Header" and b.level == 1 and first then
      first = false
      out[#out+1] = pandoc.RawBlock("latex", "\\papertitle{" .. tex(pandoc.Plain(b.content)) .. "}{" .. tex(pandoc.Plain(B[i+1].content)) .. "}{" .. tex(pandoc.Plain(B[i+2].content)) .. "}")
      i = i + 3
    elseif b.t == "Header" then
      b.level = b.level - 1
      if pandoc.utils.stringify(b) == "Abstract" then
        out[#out+1] = pandoc.RawBlock("latex", "\\paperabstract{" .. tex(pandoc.Plain(B[i+1].content)) .. "}"); i = i + 2
      else
        if pandoc.utils.stringify(b):match("^Appendix") then out[#out+1] = pandoc.RawBlock("latex", "\\needspace{16\\baselineskip}") end
        out[#out+1] = b; i = i + 1
      end
    elseif starts(b, "Table") then
      -- a longtable cannot float: make it a tabular inside a table
      local t = tex(B[i+1]):gsub("\\begin{longtable}%[%]", "\\begin{tabular}"):gsub("\\end{longtable}", "\\bottomrule\n\\end{tabular}")
      t = t:gsub("\\bottomrule\\noalign{}%s*\\endlastfoot%s*", ""):gsub("\\endhead%s*", "")
      out[#out+1] = pandoc.RawBlock("latex", "\\papertable{" .. tex(pandoc.Plain(b.content)) .. "}{" .. t .. "}"); i = i + 2
    elseif (b.t == "Para" or b.t == "Figure") and starts(B[i+1], "Figure") then
      local src; b:walk({Image = function(x) src = x.src end})
      out[#out+1] = pandoc.RawBlock("latex", "\\paperfigure{" .. drawing(src) .. "}{" .. tex(pandoc.Plain(B[i+1].content)) .. "}"); i = i + 2
    else out[#out+1] = b; i = i + 1 end
  end
  doc.blocks = out; return doc
end
