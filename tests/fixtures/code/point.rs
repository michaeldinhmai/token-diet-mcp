use std::io::{self, Read};
use std::fmt::Display as Disp;
/// A point
pub struct P { x: i32 }
impl Disp for P { fn fmt(&self) -> String { io::stdout(); String::new() } }
pub fn run(a: i32) -> i32 { a }
pub trait T { fn t(&self); }
