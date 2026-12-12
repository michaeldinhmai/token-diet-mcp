import { a, b as c } from './x';
import * as fs from 'fs';
import React from 'react';
/** Doc for Foo */
export class Foo<T> extends Bar implements Baz {
  private x: number;
  constructor(y: string) { super(); }
  /** get it */
  async get(id: string): Promise<T> { return fs.read(c(id)) as any; }
}
export interface Shape { area(): number }
export type ID = string | number;
// handles requests
export const handler = async (req: Req): Promise<void> => { a(); };
export default function main() {}
enum Color { Red }
