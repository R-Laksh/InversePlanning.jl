(define (problem miconic-problem-4)
  (:domain miconic)
  (:objects
    f1 f2 f3 f4 f5 f6 - floor
    p1 p2 p3 p4 - passenger
  )
  (:init
    (lift-at f3)

    (at p1 f2)
    (at p2 f2)
    (at p3 f5)
    (at p4 f5)

    (dest p1 f6)
    (dest p2 f1)
    (dest p3 f1)
    (dest p4 f6)

    (above f1 f2) (above f2 f3) (above f3 f4) (above f4 f5) (above f5 f6)
    (below f2 f1) (below f3 f2) (below f4 f3) (below f5 f4) (below f6 f5)

    (connected f1 f2) (connected f1 f3) (connected f1 f4) (connected f1 f5) (connected f1 f6)
    (connected f2 f1) (connected f2 f3) (connected f2 f4) (connected f2 f5) (connected f2 f6)
    (connected f3 f1) (connected f3 f2) (connected f3 f4) (connected f3 f5) (connected f3 f6)
    (connected f4 f1) (connected f4 f2) (connected f4 f3) (connected f4 f5) (connected f4 f6)
    (connected f5 f1) (connected f5 f2) (connected f5 f3) (connected f5 f4) (connected f5 f6)
    (connected f6 f1) (connected f6 f2) (connected f6 f3) (connected f6 f4) (connected f6 f5)
  )
  (:goal (and (served p1) (served p4)))
)