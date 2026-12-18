///|
test "axiom registry is closed and stable" {
  let ax = @statflow.axioms()
  inspect(ax.length(), content="6")
  inspect(
    @statflow.LN_2PI > 1.8378 && @statflow.LN_2PI < 1.8379,
    content="true",
  )
  inspect(@statflow.NUM_TOL > 0.0, content="true")
}
