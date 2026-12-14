// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join, relative } from "node:path";
import { test } from "node:test";
import ts from "@typescript/typescript6";

const ROOT = new URL("../src/features/coding/", import.meta.url).pathname;
const INTERNAL =
  /\b(native|views?|replay\w*|admission|admit\w*|reconcil\w*|reconstruct\w*|authoritative|identit\w*|captur\w*|cut|generations?|receipts?|runtimes?|mimir)\b/i;
const COMPARISONS = new Set([
  ts.SyntaxKind.EqualsEqualsEqualsToken,
  ts.SyntaxKind.ExclamationEqualsEqualsToken,
  ts.SyntaxKind.EqualsEqualsToken,
  ts.SyntaxKind.ExclamationEqualsToken,
]);

const sources = (dir: string): string[] =>
  readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return sources(path);
    return /\.tsx?$/.test(entry.name) ? [path] : [];
  });

/** A literal is only read, not shown, when it names a module or type, keys an
 * object, or is the value another one is compared against. */
const shown = (node: ts.Node) => {
  const parent = node.parent;
  return !(
    ts.isImportDeclaration(parent) ||
    ts.isExportDeclaration(parent) ||
    ts.isLiteralTypeNode(parent) ||
    ts.isCaseClause(parent) ||
    ts.isElementAccessExpression(parent) ||
    (ts.isPropertyAssignment(parent) && parent.name === node) ||
    (ts.isBinaryExpression(parent) &&
      COMPARISONS.has(parent.operatorToken.kind))
  );
};

function prose(file: string): { line: number; text: string }[] {
  const source = ts.createSourceFile(
    file,
    readFileSync(file, "utf8"),
    ts.ScriptTarget.Latest,
    true,
    file.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS,
  );
  const found: { line: number; text: string }[] = [];
  const visit = (node: ts.Node) => {
    let text: string | null = null;
    if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node))
      text = node.text;
    else if (ts.isTemplateExpression(node))
      text = [
        node.head.text,
        ...node.templateSpans.map((span) => span.literal.text),
      ].join(" ");
    else if (ts.isJsxText(node)) text = node.text;
    // Words separated by spaces read as text; identifiers, keys and paths do not.
    if (text && /\p{L}\s+\p{L}/u.test(text) && shown(node))
      found.push({
        line: source.getLineAndCharacterOfPosition(node.getStart()).line + 1,
        text: text.replace(/\s+/g, " ").trim(),
      });
    ts.forEachChild(node, visit);
  };
  visit(source);
  return found;
}

test("Coding text a person can read never uses internal words", () => {
  const files = sources(ROOT);
  assert.ok(files.length > 50, "the Coding sources were found");
  const offending = files.flatMap((file) =>
    prose(file)
      .filter(({ text }) => INTERNAL.test(text))
      .map(({ line, text }) => `${relative(ROOT, file)}:${line} ${text}`),
  );
  assert.deepEqual(offending, []);
});
