(define (domain miconic)
  (:requirements :strips :typing :equality)
  (:types passenger floor)

  (:predicates
    (lift-at ?f - floor)
    (at ?p - passenger ?f - floor)
    (in ?p - passenger)
    (served ?p - passenger)
    (dest ?p - passenger ?f - floor)
    (above ?f1 ?f2 - floor)
    (below ?f1 ?f2 - floor)
    (connected ?f1 ?f2 - floor)
  )

  (:action move-up
    :parameters (?from ?to - floor)
    :precondition (and (lift-at ?from) (above ?from ?to) (not (= ?from ?to)))
    :effect (and (not (lift-at ?from)) (lift-at ?to))
  )

  (:action move-down
    :parameters (?from ?to - floor)
    :precondition (and (lift-at ?from) (below ?from ?to) (not (= ?from ?to)))
    :effect (and (not (lift-at ?from)) (lift-at ?to))
  )

  (:action board
    :parameters (?p - passenger ?f - floor)
    :precondition (and (lift-at ?f) (at ?p ?f) (not (in ?p)) (not (served ?p)))
    :effect (and (in ?p) (not (at ?p ?f)))
  )

  (:action depart
    :parameters (?p - passenger ?f - floor)
    :precondition (and (lift-at ?f) (in ?p) (dest ?p ?f))
    :effect (and (served ?p) (not (in ?p)))
  )
)