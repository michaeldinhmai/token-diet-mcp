package x;
import java.util.List;
import static java.lang.Math.max;
import org.foo.*;
/** Service. */
public class E extends B implements I {
  /** Make one. */
  public E(int a) { }
  @Override
  public List<String> names(int n) throws IOException { return List.of(); }
  enum K { A; void k() {} }
}
interface I { void x(); }
