# Makefile for "The Foundations of Large Language Models" book

# Variables
MAIN = main
OUTPUT_DIR = out
CONTENT_DIR = content
PDF_DIR = pdfs
PDFLATEX := $(shell command -v /Library/TeX/texbin/pdflatex 2>/dev/null || command -v pdflatex)
MAKEINDEX := $(shell command -v /Library/TeX/texbin/makeindex 2>/dev/null || command -v makeindex)

# Add TeX binaries to PATH
export PATH := /Library/TeX/texbin:$(PATH)

# Cross-references are necessarily undefined until the final pass, so earlier
# passes report only errors.
LATEX_SETTLE = $(PDFLATEX) -interaction=batchmode -halt-on-error -output-directory=$(OUTPUT_DIR) $(MAIN).tex > /dev/null \
	|| { grep -A8 '^!' $(OUTPUT_DIR)/$(MAIN).log; exit 1; }

# Default target
all: book

# Build the complete book: pass 1 generates the .idx, makeindex sorts it into
# a .ind, pass 2 typesets the index and updates the TOC to include it, pass 3
# lets the TOC's own page numbers (now one chapter longer) settle.
book: setup
	@echo "Building the book..."
	@$(LATEX_SETTLE)
	$(MAKEINDEX) $(OUTPUT_DIR)/$(MAIN).idx
	@$(LATEX_SETTLE)
	$(PDFLATEX) -output-directory=$(OUTPUT_DIR) $(MAIN).tex
	@echo "Book built successfully: $(OUTPUT_DIR)/$(MAIN).pdf"

# Create necessary directories and check dependencies
setup:
	@echo "Setting up build environment..."
	@mkdir -p $(OUTPUT_DIR)
	@mkdir -p $(PDF_DIR)
	@mkdir -p $(CONTENT_DIR)
	@echo "Checking for pdflatex..."
	@which pdflatex > /dev/null || (echo "Error: pdflatex not found. Please install LaTeX." && exit 1)

# Clean build artifacts
clean:
	@echo "Cleaning build artifacts..."
	@rm -f $(OUTPUT_DIR)/*.aux $(OUTPUT_DIR)/*.log $(OUTPUT_DIR)/*.toc $(OUTPUT_DIR)/*.out $(OUTPUT_DIR)/*.idx $(OUTPUT_DIR)/*.ilg $(OUTPUT_DIR)/*.ind $(OUTPUT_DIR)/*.fdb_latexmk $(OUTPUT_DIR)/*.fls

# Clean everything including the final PDFs
distclean: clean
	@echo "Removing all generated files..."
	@rm -f $(OUTPUT_DIR)/$(MAIN).pdf

# Quick build without double compilation (for development)
quick: setup
	@echo "Quick build (single pass)..."
	$(PDFLATEX) -output-directory=$(OUTPUT_DIR) $(MAIN).tex

# Watch for changes and rebuild (requires entr)
watch:
	@echo "Watching for changes..."
	@find . -name "*.tex" | entr make quick

# Help
help:
	@echo "Available targets:"
	@echo "  all (default)  - Build the complete book"
	@echo "  book           - Build the complete book"
	@echo "  quick          - Quick build (single pass, for development)"
	@echo "  clean          - Remove build artifacts"
	@echo "  distclean      - Remove all generated files including PDFs"
	@echo "  watch          - Watch for changes and rebuild"
	@echo "  help           - Show this help message"

.PHONY: all book setup clean distclean quick watch help