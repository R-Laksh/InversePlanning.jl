(define (problem miconic-problem-1)
  (:domain miconic)
  (:objects
    f1 f2 f3 f4 - floor
    p1 p2 p3 - passenger
  )
  (:init
    (lift-at f1)

    (at p1 f1)
    (at p2 f2)
    (at p3 f3)

    (dest p1 f4)
    (dest p2 f3)
    (dest p3 f1)

    (above f1 f2) (above f2 f3) (above f3 f4)
    (below f2 f1) (below f3 f2) (below f4 f3)

    (connected f1 f2) (connected f1 f3) (connected f1 f4)
    (connected f2 f1) (connected f2 f3) (connected f2 f4)
    (connected f3 f1) (connected f3 f2) (connected f3 f4)
    (connected f4 f1) (connected f4 f2) (connected f4 f3)
  )
  (:goal (and (served p1)))
)